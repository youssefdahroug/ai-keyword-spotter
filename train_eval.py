"""Day 8: keyword spotting on 8 spoken commands.

Splits the clips by speaker (a speaker is either in train, validation or test,
never in two), fits two simple baselines, then trains a small CNN on log-mel
spectrograms and scores it once on a held-out, speaker-disjoint test set.

The training loop checkpoints after every epoch, so it can run in short chunks
on a slow machine and pick up where it left off:

    python3 train_eval.py --max-seconds 95     # repeat until it prints DONE
    python3 train_eval.py --fresh              # start over
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.fft import dct
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0
CLASSES = ["down", "go", "left", "no", "right", "stop", "up", "yes"]
CKPT = os.path.join(HERE, "ckpt.pt")


# ---------------------------------------------------------------- data split
def load():
    X = np.load(os.path.join(HERE, "X.npy"))
    y = np.load(os.path.join(HERE, "y.npy"))
    spk = np.load(os.path.join(HERE, "speakers.npy"))
    return X, y, spk


def speaker_split(y, spk, seed=SEED):
    """70/15/15 of the *speakers*, so no voice appears in two splits."""
    rng = np.random.RandomState(seed)
    speakers = np.array(sorted(set(spk)))
    rng.shuffle(speakers)
    n = len(speakers)
    n_train = int(round(0.70 * n))
    n_val = int(round(0.15 * n))
    tr_spk = set(speakers[:n_train])
    va_spk = set(speakers[n_train:n_train + n_val])
    te_spk = set(speakers[n_train + n_val:])
    tr = np.array([s in tr_spk for s in spk])
    va = np.array([s in va_spk for s in spk])
    te = np.array([s in te_spk for s in spk])
    return tr, va, te, (len(tr_spk), len(va_spk), len(te_spk))


# ---------------------------------------------------------------- baselines
def mfcc_features(X, n_mfcc=20):
    """Mean and standard deviation of MFCCs and their deltas over time."""
    mfcc = dct(X, type=2, axis=1, norm="ortho")[:, :n_mfcc, :]
    delta = np.diff(mfcc, axis=2)
    return np.concatenate([mfcc.mean(axis=2), mfcc.std(axis=2),
                           delta.mean(axis=2), delta.std(axis=2)], axis=1)


def pooled_features(X, p=4):
    """Average-pool the spectrogram to 16x24 and flatten it: a linear model that
    still sees where in frequency and time the energy sits."""
    n, f, t = X.shape
    f2, t2 = f // p * p, t // p * p
    Xc = X[:, :f2, :t2].reshape(n, f2 // p, p, t2 // p, p).mean(axis=(2, 4))
    return Xc.reshape(n, -1)


def run_baselines(X, y, tr, va, te):
    out = {}
    values, counts = np.unique(y[tr], return_counts=True)
    majority = values[np.argmax(counts)]
    out["majority_class"] = {
        "test_accuracy": float((y[te] == majority).mean()),
        "description": "always predict the most frequent training class",
    }

    for name, feats in [("mfcc_stats_logreg", mfcc_features(X)),
                        ("pooled_spectrogram_logreg", pooled_features(X))]:
        sc = StandardScaler().fit(feats[tr])
        clf = LogisticRegression(max_iter=3000, C=1.0, n_jobs=1)
        clf.fit(sc.transform(feats[tr]), y[tr])
        val_acc = accuracy_score(y[va], clf.predict(sc.transform(feats[va])))
        test_pred = clf.predict(sc.transform(feats[te]))
        out[name] = {
            "val_accuracy": float(val_acc),
            "test_accuracy": float(accuracy_score(y[te], test_pred)),
            "test_macro_f1": float(f1_score(y[te], test_pred, average="macro")),
            "n_features": int(feats.shape[1]),
        }
        print(f"  {name}: val {val_acc:.4f} test {out[name]['test_accuracy']:.4f}", flush=True)
    return out


# ---------------------------------------------------------------- the model
class CNN(nn.Module):
    """Small footprint keyword spotter: 3 conv blocks on a 32x24 log-mel patch."""

    def __init__(self, n_classes=8):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
            nn.MaxPool2d(2))
        self.b2 = nn.Sequential(
            nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(),
            nn.MaxPool2d(2))
        self.b3 = nn.Sequential(
            nn.Conv2d(48, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.MaxPool2d(2))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(96, n_classes))

    def forward(self, x):
        x = F.avg_pool2d(x, (2, 4))          # 64x98 -> 32x24
        x = self.b3(self.b2(self.b1(x)))
        x = x.mean(dim=(2, 3))
        return self.head(x)


def augment(batch):
    """Random time shift, random gain and two SpecAugment masks."""
    b, _, f, t = batch.shape
    out = batch.clone()
    for i in range(b):
        shift = int(np.random.randint(-10, 11))
        if shift:
            out[i] = torch.roll(out[i], shifts=shift, dims=2)
        out[i] = out[i] * float(np.random.uniform(0.85, 1.15))
        for _ in range(2):
            w = int(np.random.randint(0, 9))
            f0 = int(np.random.randint(0, max(1, f - w)))
            out[i, :, f0:f0 + w, :] = 0.0
        for _ in range(2):
            w = int(np.random.randint(0, 13))
            t0 = int(np.random.randint(0, max(1, t - w)))
            out[i, :, :, t0:t0 + w] = 0.0
    return out


def evaluate(model, X, y_idx, idx):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(idx), 256):
            chunk = torch.from_numpy(X[idx[i:i + 256]]).unsqueeze(1)
            preds.append(model(chunk).argmax(1).numpy())
    return np.concatenate(preds), y_idx[idx]


def train_cnn(X, y, tr, va, te, epochs=20, batch_size=128, lr=1e-3, max_seconds=95, fresh=False):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(1)

    label_to_idx = {c: i for i, c in enumerate(CLASSES)}
    y_idx = np.array([label_to_idx[v] for v in y])
    Xtr = torch.from_numpy(X[tr]).unsqueeze(1)
    ytr = torch.from_numpy(y_idx[tr])

    model = CNN(len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    start_epoch, history, best_val, best_epoch = 0, [], 0.0, -1
    best_state = None
    if os.path.exists(CKPT) and not fresh:
        ck = torch.load(CKPT, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, history = ck["epoch"], ck["history"]
        best_val, best_epoch, best_state = ck["best_val"], ck["best_epoch"], ck["best_state"]
        print(f"resuming at epoch {start_epoch + 1}", flush=True)

    n = len(Xtr)
    t0 = time.time()
    for ep in range(start_epoch + 1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total, correct, loss_sum = 0, 0, 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = augment(Xtr[idx])
            yb = ytr[idx]
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * len(idx)
            correct += int((logits.argmax(1) == yb).sum())
            total += len(idx)
        sched.step()
        val_pred, val_true = evaluate(model, X, y_idx, np.where(va)[0])
        val_acc = float((val_pred == val_true).mean())
        rec = {"epoch": ep, "train_loss": round(loss_sum / total, 4),
               "train_acc": round(correct / total, 4), "val_acc": val_acc,
               "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"  epoch {ep:2d} loss {rec['train_loss']:.4f} train {rec['train_acc']:.4f} "
              f"val {val_acc:.4f} ({rec['seconds']}s)", flush=True)
        if val_acc > best_val:
            best_val, best_epoch = val_acc, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        torch.save({"state_dict": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "history": history,
                    "best_val": best_val, "best_epoch": best_epoch,
                    "best_state": best_state}, CKPT)
        if time.time() - t0 > max_seconds and ep < epochs:
            print(f"  chunk finished after epoch {ep}; run again to continue", flush=True)
            return None
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "classes": CLASSES}, os.path.join(HERE, "model.pt"))
    return model, y_idx, best_val, best_epoch, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max-seconds", type=int, default=95)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    X, y, spk = load()
    tr, va, te, spk_counts = speaker_split(y, spk)
    print(f"clips train {tr.sum()} val {va.sum()} test {te.sum()} "
          f"speakers train/val/test {spk_counts}", flush=True)

    base_path = os.path.join(HERE, "baselines.json")
    if os.path.exists(base_path):
        baselines = json.load(open(base_path))
    else:
        print("baselines:", flush=True)
        baselines = run_baselines(X, y, tr, va, te)
        json.dump(baselines, open(base_path, "w"), indent=2)

    out = train_cnn(X, y, tr, va, te, epochs=args.epochs, max_seconds=args.max_seconds,
                    fresh=args.fresh)
    if out is None:
        return
    model, y_idx, best_val, best_epoch, history = out

    te_idx = np.where(te)[0]
    te_pred, te_true = evaluate(model, X, y_idx, te_idx)
    test_acc = float((te_pred == te_true).mean())
    macro_f1 = float(f1_score(te_true, te_pred, average="macro"))
    per_class = f1_score(te_true, te_pred, average=None, labels=list(range(len(CLASSES))))
    cm = confusion_matrix(te_true, te_pred, labels=list(range(len(CLASSES))))
    pairs = []
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": CLASSES[i], "pred": CLASSES[j], "count": int(cm[i, j])})
    pairs.sort(key=lambda d: -d["count"])

    results = {
        "dataset": "mini_speech_commands (Google Speech Commands excerpt): 8 spoken commands, 8000 one-second clips",
        "split": {"kind": "speaker-disjoint 70/15/15 by speaker id (seed 0)",
                  "train_clips": int(tr.sum()), "val_clips": int(va.sum()), "test_clips": int(te.sum()),
                  "train_speakers": spk_counts[0], "val_speakers": spk_counts[1],
                  "test_speakers": spk_counts[2]},
        "features": "64-band log-mel, 25 ms window, 10 ms hop, per-clip normalised",
        "baselines": baselines,
        "cnn": {
            "test_accuracy": test_acc,
            "test_macro_f1": macro_f1,
            "best_val_accuracy": float(best_val),
            "best_epoch": int(best_epoch),
            "epochs_run": len(history),
            "per_class_f1": {c: float(v) for c, v in zip(CLASSES, per_class)},
            "classes": CLASSES,
            "confusion_matrix": cm.tolist(),
            "top_confusions": pairs[:6],
            "history": history,
            "params": int(sum(p.numel() for p in model.parameters())),
        },
    }
    json.dump(results, open(os.path.join(HERE, "results.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in results["cnn"].items()
                      if k not in ("history", "confusion_matrix")}, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

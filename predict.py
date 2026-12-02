"""Say which command a WAV file contains.

    python3 predict.py path/to/clip.wav

Prints the top three guesses with probabilities. Needs model.pt next to this
file (it is written by train_eval.py).
"""
import os
import sys

import numpy as np
import torch

from features import log_mel, read_wav
from train_eval import CNN

HERE = os.path.dirname(os.path.abspath(__file__))


def load_model(path=os.path.join(HERE, "model.pt")):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = CNN(len(ck["classes"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["classes"]


def predict(path, model, classes, top_k=3):
    x = torch.from_numpy(log_mel(read_wav(path))).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].numpy()
    order = np.argsort(-probs)[:top_k]
    return [(classes[i], float(probs[i])) for i in order]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python3 predict.py clip.wav [more.wav ...]")
    model, classes = load_model()
    for path in sys.argv[1:]:
        print(path)
        for label, p in predict(path, model, classes):
            print(f"  {label:6s} {p * 100:5.1f}%")

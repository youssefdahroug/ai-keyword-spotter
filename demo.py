"""Draw the demo card from the real results (no made-up numbers).

    python3 demo.py     ->  demo.png (1280x860)
"""
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1280, 860
BG = (13, 17, 23)
PANEL = (22, 27, 34)
FG = (230, 237, 243)
DIM = (139, 148, 158)
GREEN = (63, 185, 80)
BLUE = (88, 166, 255)
YELLOW = (210, 168, 255)
RED = (248, 81, 73)

MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
MONO_B = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def font(size, bold=False):
    return ImageFont.truetype(MONO_B if bold else MONO, size)


r = json.load(open(os.path.join(HERE, "results.json")))
ex = json.load(open(os.path.join(HERE, "demo_examples.json")))
cnn = r["cnn"]
base = r["baselines"]

img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)

d.rectangle([0, 0, W, 8], fill=GREEN)
d.text((44, 38), "Day 8 - Keyword Spotter", font=font(36, True), fill=FG)
d.text((44, 88), "8 spoken commands from a 1-second clip, trained on one CPU core",
       font=font(21), fill=DIM)

# ---- scoreboard
y = 150
d.text((44, y), "TEST SET: 1,141 CLIPS FROM 263 SPEAKERS THE MODEL NEVER HEARD",
       font=font(17, True), fill=BLUE)
y += 34

rows = [
    ("majority class (always the same word)", base["majority_class"]["test_accuracy"], DIM),
    ("pooled spectrogram + logistic regression", base["pooled_spectrogram_logreg"]["test_accuracy"], DIM),
    ("MFCC statistics + logistic regression", base["mfcc_stats_logreg"]["test_accuracy"], DIM),
    ("log-mel CNN, 58.6k parameters", cnn["test_accuracy"], GREEN),
]
bar_x, bar_w = 620, 470
for label, acc, colour in rows:
    d.text((44, y), label, font=font(19), fill=FG if colour == GREEN else DIM)
    d.rectangle([bar_x, y + 4, bar_x + bar_w, y + 22], fill=PANEL)
    d.rectangle([bar_x, y + 4, bar_x + int(bar_w * acc), y + 22], fill=colour)
    d.text((bar_x + bar_w + 16, y), f"{acc * 100:5.2f}%", font=font(19, True),
           fill=FG if colour == GREEN else DIM)
    y += 36

y += 10
d.text((44, y), f"macro F1 {cnn['test_macro_f1']:.3f}   |   best validation accuracy "
                f"{cnn['best_val_accuracy'] * 100:.2f}% (epoch {cnn['best_epoch']} of {cnn['epochs_run']})",
       font=font(18), fill=DIM)
y += 46

# ---- real predictions
d.text((44, y), "REAL PREDICTIONS - python3 predict.py clip.wav", font=font(17, True), fill=BLUE)
y += 32
picks = [ex["confident"][0], ex["confident"][4], ex["confident"][5], ex["unsure"], ex["wrong"]]
for e in picks:
    name = os.path.basename(e["file"])
    ok = e["pred"] == e["true"]
    line1 = f"{name:26s}  true {e['true']:6s}"
    d.text((44, y), line1, font=font(18), fill=FG)
    verdict = f"-> {e['pred']:6s} {e['p'] * 100:5.1f}%"
    d.text((560, y), verdict, font=font(18, True), fill=GREEN if ok else RED)
    if not ok:
        d.text((800, y), f"(2nd: {e['second']} {e['p2'] * 100:.1f}%)", font=font(18), fill=DIM)
    y += 30

y += 14
d.text((44, y), "PER-CLASS F1", font=font(17, True), fill=BLUE)
y += 30
pc = cnn["per_class_f1"]
x = 44
for c in cnn["classes"]:
    d.text((x, y), f"{c:6s}{pc[c]:.2f}", font=font(19), fill=YELLOW if pc[c] < 0.92 else FG)
    x += 150

# ---- what the mistakes look like
y += 52
d.text((44, y), "WHAT IT STILL GETS WRONG (top confusions on the test set)", font=font(17, True), fill=BLUE)
y += 30
conf = cnn["top_confusions"][:3]
line = "     ".join(f"{c['true']} -> {c['pred']}: {c['count']}" for c in conf)
d.text((44, y), line, font=font(19), fill=FG)

# ---- footer
d.rectangle([0, H - 92, W, H], fill=PANEL)
d.text((44, H - 68), "speaker-disjoint split: 5,594 train / 1,265 validation / 1,141 test clips",
       font=font(17), fill=DIM)
d.text((44, H - 42), "64-band log-mel (25 ms window, 10 ms hop) -> 3 conv blocks -> 8 classes   "
                     "|   trained on CPU in about 10 minutes", font=font(17), fill=DIM)

img.save(os.path.join(HERE, "demo.png"))
print("wrote demo.png")

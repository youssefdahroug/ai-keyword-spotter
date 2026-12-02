# Keyword Spotter - Day 8

A small neural network that listens to a one-second clip and says which of eight
spoken commands it contains: **down, go, left, no, right, stop, up, yes**.

Everything runs on one CPU core. Training takes about ten minutes, and the
model has 58,592 parameters, small enough to sit on a microcontroller.

## Results

The test set is 1,141 clips from 263 speakers that never appear in training or
validation (the split is by speaker, not by clip, so the score is not inflated
by the same voice showing up on both sides).

| Model | Test accuracy |
|---|---|
| majority class (always the same word) | 11.92% |
| pooled spectrogram + logistic regression | 52.76% |
| MFCC statistics + logistic regression | 58.72% |
| **log-mel CNN, 58,592 parameters** | **93.87%** |

Macro F1 of the CNN is **0.939**. Per-class F1: down 0.93, go 0.90, left 0.95,
no 0.93, right 0.95, stop 0.95, up 0.94, yes 0.97.

![Results](demo.png)

## How it works

**Data.** `mini_speech_commands`, a published 8-word excerpt of Google's Speech
Commands dataset: 8,000 one-second WAV clips at 16 kHz, 1,000 per word, from
1,750 different speakers.

**Features.** Each clip is turned into a 64-band log-mel spectrogram with a
25 ms window and a 10 ms hop, so one second becomes a 64 x 98 image. The
spectrogram is normalised per clip (zero mean, unit variance), which makes the
model care about the shape of the sound rather than the recording level. All of
this is written by hand on numpy - the WAV reader is the standard library, and
the mel filterbank and the STFT are plain numpy code in `features.py`.

**Split.** 70 / 15 / 15 of the *speakers*: 5,594 training clips from 1,225
speakers, 1,265 validation clips from 262 speakers, 1,141 test clips from 263
speakers. Splitting by clip instead would put the same voice in training and
test and push the score up by several points for no real gain.

**Model.** Three convolutional blocks (24, 48, 96 channels, batch norm, 3x3
kernels, max pooling), global average pooling, dropout 0.3, one linear layer to
8 classes.

**Training.** Adam at 1e-3 with a cosine schedule, weight decay 1e-4, batch
size 128, 60 epochs. Augmentation: random time shift of up to 100 ms, random
gain, and two SpecAugment masks in frequency and time per clip. The epoch with
the best validation accuracy (epoch 56, 93.04%) is the one that gets scored on
the test set, once.

**Baselines.** Two linear models on hand-made features (MFCC means and standard
deviations, and an average-pooled spectrogram) plus the always-same-word
baseline. They are there to show how much of the result comes from the network
rather than from the task being easy.

## What it gets wrong

The confusion is between words that sound alike: down -> go (6 clips),
down -> no (6), go -> no (5). "down", "go" and "no" all have a strong vowel and
a soft ending, and on a one-second clip with background noise the network
sometimes picks the wrong one with high confidence.

## Limits worth knowing

- The vocabulary is eight words. There is no "unknown word" or "silence" class,
  so in a real device the model would answer one of the eight no matter what it
  hears. A production keyword spotter adds unknown and silence classes and is
  judged on false accepts per hour, not just accuracy.
- `mini_speech_commands` is a small excerpt of the full Speech Commands set
  (105,829 clips, 35 words). The full set is the honest benchmark.
- The test set was scored once for the model that ships here. An earlier,
  smaller 35.7k-parameter version was also built and reached 90.9% on the same
  test set; the larger model was chosen on validation accuracy, not on its test
  score.

## Try it

```bash
pip install -r requirements.txt

# features for the whole dataset (writes X.npy, y.npy, speakers.npy)
python3 features.py

# baselines + CNN (checkpoints every epoch, safe to interrupt and re-run)
python3 train_eval.py --epochs 60

# one clip
python3 predict.py mini_speech_commands/stop/01b4757a_nohash_2.wav
```

`predict.py` prints the top three guesses with probabilities.

## Files

| File | What it is |
|---|---|
| `features.py` | WAV reading, mel filterbank, log-mel spectrograms |
| `train_eval.py` | speaker split, baselines, CNN training, final test scoring |
| `predict.py` | classify a WAV file with the trained model |
| `demo.py` | draws `demo.png` from `results.json` |
| `results.json` | every number in this README, plus the training history |
| `model.pt` | the trained weights (238 KB) |

## Data and licence

Data: `mini_speech_commands`, from the TensorFlow speech commands tutorial,
which is an excerpt of the Google Speech Commands Dataset (Creative Commons
BY 4.0). Code: MIT.

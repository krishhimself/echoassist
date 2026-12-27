# EchoAssist

**Acoustic analysis and clinical decision support for lung sounds.**

Classifies respiratory recordings as normal, crackle, wheeze, or both — with a confidence score, an explanation of which part of the audio drove the decision, and a deliberate refusal when the signal is too poor to analyse.

Built for PS-S01, Healthcare domain, 24-hour hackathon.

> EchoAssist describes acoustic patterns. It does not diagnose.

---

## The core idea

**Sound becomes a picture, then we do image recognition on the picture.**

A spectrogram is a picture of sound — time on the horizontal axis, frequency on the vertical, brightness as energy. Wheezes appear as long horizontal streaks; crackles as short vertical specks. Once audio is an image, the problem becomes image classification, which is the most solved problem in machine learning.

---

## Results

| Metric | Baseline (`train.py`) | With augmentation (`train2.py`, used by the site) |
|---|---|---|
| Accuracy | 49.3% | 48.3% |
| Macro-average recall | 0.377 | **0.408** |
| Recall: normal | 0.611 | 0.601 |
| Recall: crackle | 0.513 | 0.424 |
| Recall: wheeze | 0.283 | 0.451 |
| Recall: both | 0.103 | 0.155 |

Test set: 1,885 breath cycles from 26 unseen patients. For comparison, random guessing scores 25%, and always answering "normal" scores 44% accuracy but only 0.25 macro-recall.

**Why this number is honest.** Our train/test split is patient-independent — no patient appears in both sets. Reports of 85–95% on ICBHI typically use file-level splits, which leak the same patient into both and inflate results substantially. We also report macro-recall rather than accuracy, because always predicting "normal" would score 44% accuracy while being clinically worthless.

---

## Quick start

**Requirements:** Python 3.11+, ~2 GB disk for the dataset.

```bash
git clone https://github.com/krishhimself/echoassist
cd echoassist
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt -r requirements-api.txt
```

### Add the trained model

Put `model2.pth` (made by `train2.py`) or `model.pth` (made by `train.py`) in the project folder, next to `predict.py`. If both are there, `model2.pth` is used.

Without a trained model the site still opens, but says that analysis is switched off. It never answers from an untrained network.

### Run the website

```bash
python -m uvicorn api:app --port 8080
```

Open **http://localhost:8080**. This one command runs both the website and the API. Interactive API docs are at **http://localhost:8080/docs**.

To work on the page separately, run `python -m http.server 3000` inside `frontend/` as well. The page at http://localhost:3000 finds the backend on port 8080 by itself.

### Run the Streamlit version

```bash
python -m streamlit run app.py
```

Opens at **http://localhost:8501**. A simpler dashboard on the same `analyze()` function, useful as a backup.

### Deploy on Render

- Commit the trained model (about 43 MB). The server can only use what is in the repository. GitHub's website refuses files over 25 MB, so add it with `git push`.
- `requirements.txt` installs the CPU-only build of PyTorch on purpose. The default Linux build needs more than the 512 MB of memory a free instance has, and the server is killed on the first analysis.
- A free instance goes to sleep when nobody uses it. The first visit then takes about a minute, and the page says so.

---

## Reproducing the model

Download the **ICBHI 2017 Respiratory Sound Database** (search Kaggle for "Respiratory Sound Database"), unzip into `data/`, then:

```bash
python prep.py     # 920 wav files -> 6,857 spectrogram PNGs, ~2 min
python train.py    # ResNet18 transfer learning -> model.pth, ~23 min on CPU
python train2.py   # same, with augmentation -> model2.pth (used by the site), ~2 h on CPU
python metrics.py  # model2.pth: accuracy, per-class precision/recall/F1, confusion matrix
python diag.py     # verifies training and inference preprocessing are identical
```

No GPU required.

---

## Project structure

```
echoassist/
├── prep.py          Audio -> mel spectrogram PNGs, patient-level split
├── train.py         ResNet18 transfer learning
├── train2.py        Same, with SpecAugment and stronger regularisation
├── predict.py       analyze() — the single inference interface
├── diag.py          Preprocessing parity verification
├── metrics.py       Evaluation and confusion matrix
├── api.py           FastAPI server: website, analysis, reports
├── report_generator.py  Downloadable HTML report
├── app.py           Streamlit dashboard
├── frontend/        Web frontend (HTML/CSS/JS)
├── samples/         Curated demo recordings
└── CLAUDE.md        Project spec and constraints
```

---

## How it works

```
Audio file
    ↓ load at 4000 Hz, peak normalise
Quality gate ──── fail → declined, with the reason
    ↓ duration, loudness, clipping, SNR checks
Segmentation
    ↓ 5 s windows (training uses the annotated breath cycles)
Mel spectrogram
    ↓ n_mels=64, n_fft=512, hop_length=128  →  3×64×157
ResNet18 (transfer-learned, final layer replaced)
    ↓ softmax, averaged over the windows
Explainability
    ↓ occlusion analysis + Grad-CAM
Result: label, model score, score per class, salient region, report
```

### Key parameters

```python
SR         = 4000    # Hz — Nyquist covers lung sounds below 2 kHz
N_MELS     = 64      # mel frequency bands
n_fft      = 512     # 128 ms analysis window
hop_length = 128     # 32 ms between frames
CYCLE_SECS = 5.0     # every segment padded/trimmed to this
```

These must be identical in `prep.py` and `predict.py`. A mismatch produces confident nonsense while every line of code appears to run correctly. `diag.py` verifies this: **pixel difference 0.0000** between the training and inference paths.

---

## Design decisions

**One breath cycle is one training example, not one file.** Each `.wav` ships with a `.txt` annotating every respiratory cycle and whether it contains crackles or wheezes. Using cycles rather than files turns 920 recordings into 6,857 labelled examples — a 7.5× increase from data already in the download.

**Split by patient, never by file.** Multiple recordings come from the same patient, on the same equipment, in the same room. If a patient appears in both train and test, the model learns to recognise their recording setup rather than their pathology. The split runs over patient IDs before any file is opened, followed by an assertion that the sets are disjoint. This costs roughly 20–30 percentage points of headline accuracy and is the single most important correctness property of the project.

**The spectrogram window was tuned for crackles.** librosa's default `n_fft=2048` gives a 512 ms analysis window at 4 kHz. A crackle lasts 5–20 ms — inside that window it contributes about 2% of the energy and is smeared into invisibility. The model would have been structurally incapable of detecting 27% of our data, while overall accuracy still looked acceptable. We use `n_fft=512` for a 128 ms window.

**Selection by macro-recall, not accuracy.** Accuracy is dominated by the majority class. Macro-recall weights every class equally, so it cannot be gamed by ignoring rare classes.

**Augmentation, not more epochs.** Train loss reached 0.09 while test macro-recall plateaued at 0.38 — the signature of memorisation. More epochs would have deepened it. SpecAugment kept train loss at 0.52 while macro-recall improved to 0.408, with wheeze recall up from 0.283 to 0.451 and the rarest class from 0.103 to 0.155.

**Refusal is a feature.** Recordings that are too short, too quiet, badly clipped, or nothing but steady noise are declined rather than guessed at. Rough but usable recordings, and answers with a low model score, are shown with a warning. In a clinical context a confident wrong answer is more dangerous than no answer.

---

## Explainability

**Occlusion analysis.** Each one-second chunk is muted in turn and the model re-run. The chunk causing the largest drop in confidence is the region the model relied on. This is a direct causal measurement — if removing a second collapses confidence, the model was demonstrably using it. The interface then plays that exact second, so you can hear what the model heard.

**Grad-CAM.** A gradient-based attention map over the spectrogram. Two independent methods agreeing is stronger evidence than either alone.

---

## Limitations

- Rare classes are weak. `both` is 7% of the data and requires detecting two phenomena simultaneously.
- Softmax output is **not calibrated probability**. Neural networks are systematically overconfident, which is why the interface labels it a model score rather than a confidence.
- Trained on ICBHI only — performance on other stethoscopes, populations, or recording conditions is unverified.
- **Not a medical device.** No clinical validation. Research and demonstration only.

---

## Dataset

Rocha et al., *An open access database for the evaluation of respiratory sound classification algorithms*, ICBHI 2017. 920 recordings, 126 patients, annotated at respiratory-cycle level.

---

## License

MIT

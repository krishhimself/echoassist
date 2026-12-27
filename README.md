# EchoAssist

**Acoustic analysis and clinical decision support for lung sounds.**

Classifies respiratory recordings as normal, crackle, wheeze, or both — with a confidence score, an explanation of which part of the audio drove the decision, and a deliberate refusal when the signal is too poor to analyse.

Built for PS-S01, Healthcare domain, 24-hour hackathon.

> EchoAssist describes acoustic patterns. It does not diagnose.

---

## The core idea

**Two experts listen to every recording, and their evidence is added up.**

**One looks at a picture.** A spectrogram is a picture of sound — time on the horizontal axis, frequency on the vertical, brightness as energy. Wheezes appear as long horizontal streaks; crackles as short vertical specks. A ResNet18, a network made for recognising images, judges that picture.

**One measures.** A wheeze is a steady tone and a crackle is a sudden jump, so `measure.py` measures exactly that: how long tones last, how far they stick out, how sharp and how frequent the jumps are. A tiny neural network judges those 90 numbers.

---

## Results

Tested on three groups of patients the model never heard. Settings were chosen by cross-validation on the training patients, not on these.

| Test | Patients | Recordings | Average over the four classes (macro-recall) | Recordings right | Always giving the most common answer |
|---|---|---|---|---|---|
| ICBHI: adults | 26 | 242 | **42.6%** | 44.6% | 34.3% |
| SPRSound 2025: children | 162 | 1,307 | **39.8%** | 44.1% | 48.0% |
| KAUH: adults, another country, a stethoscope the model never learned from | 111 | 111 | **45.1%** | 44.1% | 36.9% |

Look at the bold column. Guessing, or always giving the same answer, scores 25% there. "Recordings right" depends on how common each sound is: on the children, always saying "normal" would be right more often than the model is. (KAUH has only 2 recordings of `both`, so its average is less certain.)

**So the model has learned something real, and it is still wrong more often than right.** Four-class lung sound classification on unseen patients is hard.

Per class, on the 242 ICBHI recordings:

| | Precision | Recall | F1 |
|---|---|---|---|
| normal | 0.32 | 0.37 | 0.34 |
| crackle | 0.53 | 0.67 | 0.59 |
| wheeze | 0.43 | 0.44 | 0.44 |
| both | 0.48 | 0.21 | 0.30 |

![Confusion matrix](confusion_matrix.png)

The most common mistake: half of the normal recordings were called crackle.

### What helped, and what did not

Cross-validation on the 100 ICBHI training patients. Every patient was judged by a model that had never heard them.

| Version | Recordings right | Macro-recall | 5-second pieces right | Macro-recall |
|---|---|---|---|---|
| ResNet18, trained the August way (single breaths) | 38.6% | 36.4% | 43.2% | 37.4% |
| ResNet18, trained on 5-second pieces | 39.4% | 35.5% | 42.0% | 36.9% |
| ... and on 693 children as well | 38.9% | 36.9% | 43.5% | 40.7% |
| Measurement network alone | 47.6% | 44.9% | 48.3% | 46.4% |
| **Both experts (the website)** | **46.6%** | **43.4%** | **50.2%** | **47.4%** |

- **The measurements made the difference.** The final model beat every version without them in at least 996 of 1,000 random re-draws of the patients.
- Training on 5-second pieces instead of single breaths made no measurable difference by itself.
- Adding the ResNet18 to the measurements helps on 5-second pieces and makes no real difference on whole recordings.
- Cleaning the noise first made the ResNet18 worse. Two ways were tried, each on two of the five patient groups: removing the low rumble, and evening out the steady background.
- Pictures with a finer time resolution, meant to show crackles better, helped the ResNet18 a little. Together with the measurements the gain was too small to be sure of.

---

## Quick start

**Requirements:** Python 3.11+. The trained model is included, so no dataset is needed to run it.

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

- `model3.pth` must stay in the repository. The server can only use what is there. Without it the site opens, but says that analysis is switched off.
- `requirements.txt` installs the CPU-only build of PyTorch on purpose. The default Linux build needs more than the 512 MB of memory a free instance has, and the server is killed on the first analysis.
- A free instance goes to sleep when nobody uses it. The first visit then takes about a minute, and the page says so.

---

## Reproducing the model

```bash
# 1. ICBHI 2017 (search Kaggle for "Respiratory Sound Database"): unzip into data/ICBHI_final_database/
# 2. SPRSound, children's lung sounds, about 2 GB:
git clone https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound data/SPRSound

python train3.py           # trains on 789 patients, tests on patients it has never heard -> model3.pth
python train3.py --test    # only tests the model3.pth that is already there
```

No GPU required. On one processor core, training takes about 30 minutes and testing about 10.

`prep.py`, `train.py`, `train2.py` and `metrics.py` are the August hackathon version, kept for comparison. The website does not use them.

---

## Project structure

```
echoassist/
├── predict.py       analyze() — reads audio, asks both experts, explains the answer
├── measure.py       The 90 measurements of the sound itself
├── train3.py        Trains and tests the model, using the same functions as the website
├── model3.pth       The trained model (both experts)
├── api.py           FastAPI server: website, analysis, reports
├── report_generator.py  Downloadable HTML report
├── app.py           Streamlit dashboard
├── frontend/        Web frontend (HTML/CSS/JS)
├── samples/         Demo recordings, none of them used for training
├── diag.py          Checks that the August pictures and the website's pictures are the same
├── prep.py, train.py, train2.py, metrics.py    August version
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
    ↓ 5 s windows
    ├── Mel spectrogram, 3×64×157  →  ResNet18 (transfer-learned)
    └── 90 measurements (measure.py)  →  tiny neural network
    ↓ evidence added up, separately for crackles and for wheezes
Score per class, averaged over the windows
    ↓ occlusion analysis + Grad-CAM + longest steady tone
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

These must be identical in training and prediction. A mismatch produces confident nonsense while every line of code appears to run correctly. So there is only one copy: `train3.py` calls the website's own functions, `predict.pictures()` and `measure.measure()`.

---

## Design decisions

**Two experts instead of one bigger network.** In cross-validation, tiny networks of about 3,000 weights beat the ResNet18 with its 11 million (see the table above). With so few patients, being told what to listen for beats having to discover it. The ResNet18's evidence counts half, and it provides the Grad-CAM picture.

**Test on a stethoscope the model has never heard.** Our first version of the measurement network learned from adults only. On adults it looked like a clear improvement. On children, recorded with another stethoscope, it called 85% of the normal recordings abnormal and got 14% right. An average over familiar patients had hidden that completely. (This showed up on the test children, so the fix was developed and checked on the other children before testing again.) Now it learns from both groups, and the website warns when a recording sounds unlike anything in the training data.

**Split by patient, never by file.** Multiple recordings come from the same patient, on the same equipment, in the same room. If a patient appears in both train and test, the model learns to recognise their recording setup rather than their pathology. The split runs over patient IDs before any file is opened, followed by an assertion that the sets are disjoint. This lowers the headline accuracy and is the single most important correctness property of the project.

**The spectrogram window was tuned for crackles.** librosa's default `n_fft=2048` gives a 512 ms analysis window at 4 kHz. A crackle lasts 5–20 ms — inside that window it contributes about 2% of the energy and is smeared into invisibility. The model would have been structurally incapable of detecting 27% of our data, while overall accuracy still looked acceptable. We use `n_fft=512` for a 128 ms window.

**Selection by macro-recall, not accuracy.** Accuracy is dominated by the majority class. Macro-recall weights every class equally, so it cannot be gamed by ignoring rare classes.

**More patients, not more epochs.** 100 patients are too few to learn from without memorising them, so 693 children from SPRSound were added. Each training example first picks a sound, then a patient, then a place in a recording, so a few patients with hundreds of breaths cannot dominate. Half of the examples are two recordings laid over each other, which creates real "both" examples.

**No noise cleaning before the model, on purpose.** Removing the low rumble and evening out the steady background were both tested in cross-validation, and both made the picture network worse. Noise is handled by the quality gate instead, which declines a recording when nothing stands out from the noise.

**Refusal is a feature.** Recordings that are too short, too quiet, badly clipped, or nothing but steady noise are declined rather than guessed at. On all 920 ICBHI recordings that is 3.0%. Rough but usable recordings, unfamiliar-sounding ones, and answers with a low model score are shown with a warning. In a clinical context a confident wrong answer is more dangerous than no answer.

---

## Explainability

**Occlusion analysis.** Each one-second chunk is left out in turn and both experts judge again. The chunk causing the largest drop in confidence is the region the model relied on. This is a direct causal measurement — if removing a second collapses confidence, the model was demonstrably using it. The interface then plays that exact second, so you can hear what the model heard.

**Grad-CAM.** A gradient-based attention map over the spectrogram. It shows where the picture network looked. It says nothing about the measurement network.

**Longest steady tone.** The result names the length and pitch of the longest steady tone, next to what is usual without a wheeze. This is one of the 90 measurements, and one you can check by ear.

---

## Limitations

- **It is wrong more often than right on new patients.** See Results. Use it to explore recordings, never to decide anything.
- **It is too quick to say "crackle".** Half of the normal ICBHI test recordings were called crackle.
- `both` is the weakest class, because two sounds have to be found at once.
- **An unfamiliar stethoscope makes it worse.** With one stethoscope left out of training, the measurement network got 1 to 14 percentage points fewer recordings right on it. The website warns when a recording sounds unfamiliar, but it does not notice every one. It misses some speech, too.
- The result is shown as a model score, not a probability of being right.
- Real use would need far more patients, and testing with doctors.
- **Not a medical device.** No clinical validation. Research and demonstration only.

---

## Data and credits

- **ICBHI 2017** (training and test): Rocha et al., *An open access database for the evaluation of respiratory sound classification algorithms*. 920 recordings, 126 patients.
- **SPRSound** (training and test): Zhang et al., *SPRSound: Open-Source SJTU Paediatric Respiratory Sound Database*, CC BY 4.0. Low-pitched wheezes (rhonchi) are counted as wheezes here.
- **KAUH** (test only): Fraiwan et al., *A dataset of lung sounds recorded from the chest wall using an electronic stethoscope*, CC BY 4.0.
- Starting point of the network: ResNet18 trained on ImageNet photos, `resnet18.a1_in1k` from timm (Apache 2.0).

---

## License

MIT

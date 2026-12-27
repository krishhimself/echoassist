# EchoAssist — lung sound classifier (24-hour hackathon)

## Goal
Classify respiratory audio into: normal / crackle / wheeze / both.
Deliverables required by the problem statement:
- Noise reduction before analysis
- Feature extraction (spectrograms, wheeze/crackle segmentation)
- Classifier: normal + 3 abnormal classes, with confidence scores
- Explainability: show WHICH part of the audio drove the decision
- Streamlit dashboard demoing the pipeline end-to-end
- Metrics: accuracy, precision, recall, F1 per class
- Graceful handling of silent / corrupt / unusable audio (never crash)
Scope limit: describe the SOUND only. Never output a diagnosis.

## Environment — confirmed, do not change or "upgrade"
- Windows, PowerShell
- Python 3.14, virtualenv at .venv
- librosa 1.0.0, torch 2.13.0+cpu, torchvision, streamlit, scikit-learn
- CPU ONLY. No GPU. torch.cuda.is_available() is False.
- ALWAYS run python as `.venv\Scripts\python.exe`, never bare `python`.
  Bare python misses the venv and fails with "no module named librosa".

## CPU constraints — these drive design choices
- Keep spectrograms small, ~64 px tall. Do NOT resize to 224x224.
- Prefer ResNet18 over anything larger.
- Avoid librosa.util.* helpers (1.0 API uncertain) — use numpy for
  padding and trimming.
- Mel spectrogram params (MUST be identical in prep.py and predict.py):
  n_mels=64, n_fft=512, hop_length=128, sr=4000
  (n_fft=512 → 128ms window, resolves crackles which are 5-20ms transients)
- The model's input is made by predict.pictures() and measure.measure().
  train3.py imports both. Never write a second copy: a mismatch gives
  confident nonsense.
- prep.py, train.py, train2.py and metrics.py are the August version (single
  breaths, picture only). The website uses the model made by train3.py.

## The model — two experts, their evidence is added up (predict.listen)
- Picture network: ResNet18 on the mel spectrogram. Counts half.
- Measurement network: 6 tiny networks on 90 numbers from measure.py
  (how long steady tones last, how sharp jumps are).
- Both learn from adults (ICBHI) AND children (SPRSound). With a measurement
  network trained on adults only, 85% of normal children's recordings were
  called abnormal. So test every change on a stethoscope it never heard.

## Dataset — ICBHI 2017 Respiratory Sound Database, under data/
Each X.wav has a matching X.txt in the same folder.
EVERY LINE of the .txt is ONE BREATH CYCLE, four columns:

    start_time  end_time  crackles(0/1)  wheezes(0/1)

Label mapping:
    0 0 -> normal
    1 0 -> crackle
    0 1 -> wheeze
    1 1 -> both

Filename format: patientID_recordingIndex_chestLocation_mode_device.wav
Example: 101_1b1_Al_sc_Meditron.wav  ->  patient ID is 101
Patient ID = the number before the FIRST underscore.

## Non-negotiable rules
1. Train/test split MUST be by patient ID, never by file.
   No patient may appear in both train and test. This is the single
   most important correctness rule in the project.
2. SR = 4000 everywhere. The exact same sample rate in training and
   in prediction. A mismatch silently produces garbage output.
3. Labels come from the breath cycles, never one label for a whole file.
   train3.py learns from 5-second pieces (what the website analyses) plus
   single breaths. A piece has a sound if any breath inside it has.
4. The "normal" class heavily dominates. Balance the classes in training
   and report per-class recall, not just accuracy.
5. Normalise audio identically in training and prediction.

## File plan
- prep.py     audio -> spectrogram PNGs in spectrograms/{train,test}/{class}/
- train3.py   trains and tests the website's model -> model3.pth
- train.py    ResNet18 transfer learning -> model.pth (August)
- measure.py  90 plain measurements of up to 5 seconds of audio
- predict.py  the analyze() function below
- app.py      Streamlit dashboard
- metrics.py  confusion matrix, per-class report, plots

## Contract — predict.py must expose exactly this
def analyze(audio_file) -> dict with keys:
    label        str, one of the 4 classes
    confidence   float 0-1
    all_probs    dict of class -> probability
    quality      "good" | "poor"
    cycles       list of (start_sec, end_sec, label)
    salient      (start_sec, end_sec) most influential region
    spec         the spectrogram array (of window)
    window       (start_sec, end_sec) of the 5 s shown in spec and gradcam
    also: quality_reason, duration, gradcam, heatmap_timeline,
    evidence_regions, salient_clip, tone (longest steady tone)
All times are seconds from the start of the recording.
A refusal returns only: error, quality="rejected", quality_reason.
Other files import ONLY this function. Do not change these key names —
app.py is built against them in parallel.

## Explainability approach (keep it simple)
Mute one-second chunks of the audio one at a time, re-predict, and find
which chunk causes the largest confidence drop. That chunk is "salient".
A plain loop. No Grad-CAM library needed.

## Graceful refusal
Before predicting, reject with a clear message if:
- duration < 2 seconds
- duration > 10 minutes
- silence, or RMS below 0.008
- clipping above 10%, or signal less than 3 dB above the noise
  (limits measured on real ICBHI recordings, see predict.py)
Top confidence < 0.5 is shown with a warning, not refused. So is a recording
that sounds unlike the training data (UNUSUAL_WARN in predict.py).
Never crash. Never guess on unusable audio.
Never fall back to an untrained model: raise ModelNotReady.

## Memory: the live server has 512 MB
- Keep the CPU-only PyTorch index in requirements.txt.
- Run every analysis on the single worker thread in predict.py.
- Decode audio in blocks (_read_audio), never a whole file at once.

## Working style
- Work ONE file at a time. Do not scaffold the whole project at once.
- After writing a script, RUN it and show me the real output.
- Test on 10 files before processing all 920.
- Never invent the dataset format — print a real file and check.
- git commit after each file works. Never commit data/ or spectrograms/.
  The trained model3.pth is the one exception: the live site needs it.
- Choose settings by cross-validation on the training patients. The 26 ICBHI
  test patients, SPRSound 2025 and KAUH are only for the final test.
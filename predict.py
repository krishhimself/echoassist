"""
predict.py  —  inference on a single audio file

Two experts listen to every 5-second piece, and their evidence is added up:
  * the picture network: a ResNet18 looking at the mel spectrogram
  * the measurement network: a tiny network on the numbers from measure.py

Public API (imported by api.py and app.py):
    analyze(audio_file)  -> dict   full pipeline, CLAUDE.md contract
    ModelNotReady        -> raised when there is no trained model to use
    predict_cycle(y)     -> (label, confidence, probs_dict)
    generate_gradcam(y)  -> ndarray (64x157 heatmap)
Constants re-exported for app.py:
    SR, CYCLE_SECS, CYCLE_SAMPLES, N_MELS, N_FFT, HOP_LENGTH, CLASSES
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import librosa
from matplotlib import colormaps
import soundfile as sf
import soxr
import torch
import torch.nn as nn
torch.set_num_threads(1)
from torchvision import models
from PIL import Image

from measure import longest_tone, measure

log = logging.getLogger("echoassist")

# ── constants (train3.py imports these, so training and the website always agree) ─
SR            = 4000
CYCLE_SECS    = 5.0
CYCLE_SAMPLES = int(SR * CYCLE_SECS)   # 20 000
N_MELS        = 64
N_FFT         = 512
HOP_LENGTH    = 128
CLASSES       = ["both", "crackle", "normal", "wheeze"]

MIN_DURATION  = 2.0
MAX_DURATION  = 600.0   # 10 minutes. Longer would keep everyone else waiting
SILENCE_THR   = 0.005
CONF_LOW      = 0.50    # below this the answer is still shown, but flagged as uncertain. In cross-validation
                        # answers above it were right 56% of the time, answers below it 38%
UNUSUAL_WARN  = 0.08    # share of the 90 measurements outside the range seen in training. More than this gets a
                        # warning. That happens to 2% of new patients on known stethoscopes, but to 65% of
                        # recordings from a stethoscope and age group that were left out of training
TONE_USUAL    = 0.11    # seconds: 3 of 4 pieces without a wheeze have no steady tone longer than this

# Signal quality limits. REFUSE = nothing breath-like to analyse.
# WARN = a real but rough recording: analyse it and say so.
# On all 920 ICBHI recordings these limits refuse 28 (3.0%): 22 too quiet, 5 with only
# steady noise, 1 badly distorted. Pure noise and mains hum measure under 1 dB.
RMS_MIN_THR   = 0.008   # RMS below this = too quiet
SNR_REFUSE_DB = 3.0
SNR_WARN_DB   = 6.0
CLIP_REFUSE   = 0.10    # share of samples stuck at maximum amplitude
CLIP_WARN     = 0.01

# Absolute paths, so the app works no matter which folder it is started from.
BASE_DIR    = Path(__file__).resolve().parent
MODEL_FILE  = BASE_DIR / "model3.pth"   # made by train3.py

_model      = None   # (picture network, measurement network), once loaded
_model_lock = threading.Lock()

# Every analysis runs on this one thread. They must not overlap (Grad-CAM hooks the shared
# model), and PyTorch keeps about 16 MB for each thread that has ever run the model, so
# letting every web request use its own thread runs a 512 MB server out of memory.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis")


class ModelNotReady(RuntimeError):
    """There is no usable trained model. Never fall back to an untrained one."""


# ── model loading ─────────────────────────────────────────────────────────────
def _load() -> tuple[nn.Module, dict]:
    global _model
    if _model is None:
        with _model_lock:   # visitors arriving together must not each load their own copy
            if _model is None:
                _model = _read_model()
    return _model


def _load_model() -> nn.Module:
    """The picture network."""
    return _load()[0]


def _read_model() -> tuple[nn.Module, dict]:
    path = MODEL_FILE
    if not path.exists():
        raise ModelNotReady(f"No trained model found. Put {path.name} next to predict.py, "
                            "or run train3.py to create it.")

    try:   # the picture network is stored in half precision to keep the file small
        saved     = torch.load(path, map_location="cpu", weights_only=True)
        state     = {k: v.float() if v.is_floating_point() else v for k, v in saved["picture"].items()}
        tiny      = {k: v.numpy() for k, v in saved["measurements"].items()}
        n_batches = int(state["bn1.num_batches_tracked"])
        n_out     = state["fc.weight"].shape[0]
    except Exception as exc:
        raise ModelNotReady(f"{path.name} could not be read. It may be damaged, incomplete or from an "
                            "older version, so download it again.") from exc

    # Batch-norm layers count the batches they were trained on. Zero means the file
    # holds random starting weights, whose predictions are meaningless.
    if n_batches == 0:
        raise ModelNotReady(f"{path.name} has never been trained (random weights). "
                            "Replace it with the file produced by train3.py.")
    if n_out != len(CLASSES):
        raise ModelNotReady(f"{path.name} has {n_out} outputs, but train3.py produces "
                            f"{len(CLASSES)} ({', '.join(CLASSES)}).")

    with torch.device("meta"):   # layout only, so no second 45 MB copy is created and discarded
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    m.load_state_dict(state, assign=True)
    m.eval()
    m.requires_grad_(False)   # Grad-CAM needs gradients of the picture, not 11 million weights
    log.info("Loaded trained model %s", path.name)
    return m, tiny


# ── audio helpers ─────────────────────────────────────────────────────────────
def _read_audio(audio_file) -> np.ndarray:
    """Mono audio at SR. Gives the same samples as librosa.load(audio_file, sr=SR).

    Works through the file 10 s at a time, because decoding a long phone recording in
    one go needs more memory than a small server has. Stops just past MAX_DURATION.
    """
    parts, n_read = [np.zeros(0, np.float32)], 0
    with sf.SoundFile(audio_file) as f:
        rate      = f.samplerate
        resampler = soxr.ResampleStream(rate, SR, 1, dtype="float32", quality="HQ")
        for block in f.blocks(blocksize=10 * rate, dtype="float32", always_2d=True):
            mono    = block.mean(axis=1)
            n_read += len(mono)
            parts.append(mono if rate == SR else resampler.resample_chunk(mono))
            if n_read > MAX_DURATION * rate:
                break
    if rate != SR:
        parts.append(resampler.resample_chunk(np.zeros(0, np.float32), last=True))
    return _pad_or_trim(np.concatenate(parts), int(np.ceil(n_read * SR / rate)))


def _pad_or_trim(audio: np.ndarray, target: int) -> np.ndarray:
    if len(audio) >= target:
        return audio[:target]
    return np.concatenate([audio, np.zeros(target - len(audio), dtype=audio.dtype)])


# ── what the model sees ───────────────────────────────────────────────────────
_MEL    = torch.tensor(librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS))
_WINDOW = torch.hann_window(N_FFT)
_MAGMA  = torch.tensor((colormaps["magma"](np.arange(256))[:, :3] * 255).astype(np.uint8) / 255, dtype=torch.float32)
_MEAN   = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD    = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def pictures(audio: torch.Tensor) -> torch.Tensor:
    """(n, 20000) samples -> (n, 3, 64, 157) mel spectrogram pictures, row 0 = highest frequency.

    The one place where sound becomes a picture. train3.py calls this same function, so what the
    model learned from and what the website shows it can never differ.
    """
    power = torch.stft(audio, N_FFT, HOP_LENGTH, window=_WINDOW, center=True, pad_mode="constant",
                       return_complex=True).abs() ** 2
    db   = 10 * torch.log10((_MEL @ power).clamp_min(1e-10))
    db   = torch.maximum(db, db.amax((1, 2), keepdim=True) - 80).flip(1)
    low  = db.amin((1, 2), keepdim=True)
    grey = (db - low) / (db.amax((1, 2), keepdim=True) - low).clamp_min(1e-9)
    return (_MAGMA[(grey * 256).long().clamp(0, 255)].permute(0, 3, 1, 2) - _MEAN) / _STD


def _audio_to_tensor(y: np.ndarray) -> torch.Tensor:
    return pictures(torch.from_numpy(np.asarray(y, dtype=np.float32))[None])


def _infer(tensor: torch.Tensor) -> np.ndarray:
    """The picture network's opinion: probability of each class, in CLASSES order."""
    with torch.no_grad():
        return torch.softmax(_load_model()(tensor), dim=1)[0].numpy()


# ── the two experts ───────────────────────────────────────────────────────────
def _measurement_evidence(numbers: np.ndarray, tiny: dict) -> np.ndarray:
    """(crackle, wheeze) evidence from measure(). Above 0 speaks for the sound, below 0 against it."""
    x = (np.clip(numbers, tiny["low"], tiny["high"]) - tiny["mean"]) / tiny["std"]
    hidden = np.maximum(np.einsum("m,nhm->nh", x, tiny["w1"]) + tiny["b1"], 0)     # n small networks, averaged
    return (np.einsum("nh,noh->no", hidden, tiny["w2"]) + tiny["b2"]).mean(axis=0)


def _picture_evidence(y: np.ndarray) -> np.ndarray:
    """(crackle, wheeze) evidence from the picture network."""
    p     = _infer(_audio_to_tensor(_pad_or_trim(y, CYCLE_SAMPLES)))
    sound = np.clip([p[0] + p[1], p[0] + p[3]], 1e-4, 1 - 1e-4)
    return np.log(sound / (1 - sound))


def listen(y: np.ndarray, numbers: np.ndarray | None = None, without: int | None = None) -> np.ndarray:
    """Probability of each class, in CLASSES order, for up to 5 seconds of audio.

    numbers    measure(y), if it is already known
    without=k  leaves out second k, which shows how much the answer depends on that second
    """
    if without is not None:
        a, b    = without * SR, (without + 1) * SR
        numbers = measure(np.concatenate([y[:a], y[b:]]))                 # cut out, so silence is not measured as a jump
        y       = np.concatenate([y[:a], np.zeros_like(y[a:b]), y[b:]])   # a dark column in the picture
    elif numbers is None:
        numbers = measure(y)
    tiny = _load()[1]
    evidence = _measurement_evidence(numbers, tiny) + tiny["picture_share"] * _picture_evidence(y) + tiny["limits"]
    crackle, wheeze = 1 / (1 + np.exp(-evidence))
    return np.array([crackle * wheeze, crackle * (1 - wheeze), (1 - crackle) * (1 - wheeze), (1 - crackle) * wheeze])


# ── Grad-CAM Heatmap Generator ────────────────────────────────────────────────
def generate_gradcam(y: np.ndarray, target_label: str | None = None) -> np.ndarray:
    """Grad-CAM heatmap (64x157) from the final conv layer.
    Row 0 is the HIGHEST frequency, because the model sees the spectrogram flipped."""
    m = _load_model()

    probe = _pad_or_trim(y, CYCLE_SAMPLES)
    tensor = _audio_to_tensor(probe)
    tensor.requires_grad = True

    activations = []
    gradients = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer = m.layer4[-1]
    h1 = target_layer.register_forward_hook(forward_hook)
    h2 = target_layer.register_full_backward_hook(backward_hook)

    output = m(tensor)[0]  # one logit per class
    score  = output[CLASSES.index(target_label)] if target_label in CLASSES else output.max()

    score.backward()

    h1.remove()
    h2.remove()

    if not activations or not gradients:
        return np.zeros((N_MELS, 157), dtype=np.float32)

    act = activations[0].detach().cpu().numpy()[0]
    grad = gradients[0].detach().cpu().numpy()[0]

    weights = np.mean(grad, axis=(1, 2))
    cam = np.zeros(act.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * act[i]

    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam = cam / cam.max()

    cam_img = Image.fromarray((cam * 255).astype(np.uint8))
    cam_resized = cam_img.resize((157, N_MELS), resample=Image.BILINEAR)
    return np.array(cam_resized, dtype=np.float32) / 255.0


# ── public: single-cycle prediction ──────────────────────────────────────────
def predict_cycle(y: np.ndarray) -> tuple:
    probs = listen(y[:CYCLE_SAMPLES])
    idx   = int(np.argmax(probs))
    return CLASSES[idx], float(probs[idx]), {c: float(p) for c, p in zip(CLASSES, probs)}


# ── signal quality checks ─────────────────────────────────────────────────────
def _check_signal_quality(y_raw: np.ndarray, sr: int = SR) -> tuple[str, str]:
    """Check raw (unnormalised) audio. Returns ("ok" | "warn" | "refuse", reason)."""
    abs_y = np.abs(y_raw)
    clip  = float(np.mean(abs_y >= 0.99 * abs_y.max()))
    rms   = float(np.sqrt(np.mean(y_raw ** 2)))

    # Noise floor = quietest 10% of 25 ms frames. Breathing rises and falls, so it sits
    # well above that floor; steady noise does not.
    frame_len = int(0.025 * sr)
    hop       = frame_len // 2
    n_frames  = max(1, (len(y_raw) - frame_len) // hop)
    frames    = np.array([np.sqrt(np.mean(y_raw[i * hop : i * hop + frame_len] ** 2))
                          for i in range(n_frames)])
    floor  = float(np.percentile(frames, 10))
    snr_db = 20.0 * np.log10(rms / floor) if floor > 0 else 60.0

    if rms < RMS_MIN_THR:
        return "refuse", "The recording is too quiet. Move the microphone closer or raise its level."
    if snr_db < SNR_REFUSE_DB:
        return "refuse", ("Only steady background noise was found, with no breathing standing out "
                          f"from it (signal is {max(snr_db, 0):.1f} dB above the noise). "
                          "Try again somewhere quieter.")
    if clip > CLIP_REFUSE:
        return "refuse", (f"The recording is badly distorted: {clip:.0%} of it is stuck at maximum "
                          "volume. Lower the input level and record again.")

    notes = []
    if clip > CLIP_WARN:
        notes.append(f"Slightly distorted ({clip:.1%} of the audio hits maximum volume).")
    if snr_db < SNR_WARN_DB:
        notes.append(f"Noisy recording (signal is {snr_db:.1f} dB above the noise).")
    return ("warn", " ".join(notes)) if notes else ("ok", "Passed all signal quality checks")


def _refuse(reason: str) -> dict:
    return {"error": reason, "quality": "rejected", "quality_reason": reason}


def _window_starts(n_samples: int) -> list[int]:
    """Start of each 5 s window. A leftover tail counts if it is long enough to analyse."""
    starts = list(range(0, n_samples - CYCLE_SAMPLES + 1, CYCLE_SAMPLES))
    tail   = n_samples - len(starts) * CYCLE_SAMPLES
    if not starts or tail >= MIN_DURATION * SR:
        starts.append(len(starts) * CYCLE_SAMPLES)
    return starts


# ── public: full analyze pipeline (CLAUDE.md contract) ───────────────────────
def analyze(audio_file) -> dict:
    """All times in the result are seconds from the start of the recording."""
    return _worker.submit(_analyze, audio_file).result()


def _analyze(audio_file) -> dict:
    _load_model()   # fail clearly, before doing any work

    try:
        y = _read_audio(audio_file)
    except Exception as exc:
        log.warning("Could not read audio: %s", exc)
        return _refuse("This file could not be read as audio. Try a WAV, MP3, FLAC or OGG recording.")

    duration = len(y) / SR
    if duration < MIN_DURATION:
        return _refuse(f"The recording is too short ({duration:.1f} s). "
                       f"At least {MIN_DURATION:.0f} seconds are needed.")
    if duration > MAX_DURATION:
        return _refuse(f"The recording is longer than {MAX_DURATION / 60:.0f} minutes. "
                       "Please trim it to the part you want analysed.")

    peak = float(np.max(np.abs(y)))
    if peak < SILENCE_THR:
        return _refuse("The recording appears to be silent. Check your microphone and record again.")

    signal, signal_note = _check_signal_quality(y)
    if signal == "refuse":
        return _refuse(signal_note)

    y = y / peak

    # ── classify every 5 s window, then average ──────────────────────────
    starts  = _window_starts(len(y))
    pieces  = [y[s : s + CYCLE_SAMPLES] for s in starts]
    numbers = np.array([measure(piece) for piece in pieces])
    probs   = np.array([listen(piece, n) for piece, n in zip(pieces, numbers)])
    cycles  = [(s / SR, min(s / SR + CYCLE_SECS, duration), CLASSES[int(p.argmax())])
               for s, p in zip(starts, probs)]

    mean_probs = probs.mean(axis=0)
    top_idx    = int(mean_probs.argmax())
    label      = CLASSES[top_idx]
    confidence = float(mean_probs[top_idx])

    notes = [signal_note] if signal == "warn" else []
    tiny  = _load()[1]
    if np.mean((numbers < tiny["low"]) | (numbers > tiny["high"])) > UNUSUAL_WARN:
        notes.append("This recording sounds unlike the ones the model learned from. A different stethoscope or "
                     "microphone, or talking, can cause that. The result may be wrong.")
    if confidence < CONF_LOW:
        notes.append(f"Low model score ({confidence:.0%}). Treat this result as uncertain.")

    # ── explain the window that supports the answer most ─────────────────
    best   = int(probs[:, top_idx].argmax())
    offset = starts[best] / SR
    audio  = pieces[best]
    probe  = _pad_or_trim(audio, CYCLE_SAMPLES)

    # Occlusion: leave out one second at a time and see how far the score falls
    heatmap_timeline = []
    for k in range(int(np.ceil(len(audio) / SR))):
        drop = float(probs[best, top_idx] - listen(audio, without=k)[top_idx])
        heatmap_timeline.append((offset + k, min(offset + k + 1, duration), drop))

    t0, t1, best_drop = max(heatmap_timeline, key=lambda seg: seg[2])
    evidence_regions  = [seg for seg in heatmap_timeline if seg[2] >= max(best_drop * 0.5, 0.01)]

    mel  = librosa.feature.melspectrogram(y=probe, sr=SR, n_mels=N_MELS,
                                           n_fft=N_FFT, hop_length=HOP_LENGTH)
    spec = librosa.power_to_db(mel, ref=np.max)
    tone_secs, tone_pitch = longest_tone(numbers[best])

    return {
        "label":            label,
        "confidence":       confidence,
        "all_probs":        {c: float(p) for c, p in zip(CLASSES, mean_probs)},
        "quality":          "poor" if notes else "good",
        "quality_reason":   " ".join(notes) or signal_note,
        "duration":         duration,
        "cycles":           cycles,
        "window":           (offset, offset + CYCLE_SECS),   # what spec and gradcam show
        "salient":          (t0, t1),
        "salient_clip":     y[int(t0 * SR) : int(t1 * SR)],
        "heatmap_timeline": heatmap_timeline,
        "evidence_regions": evidence_regions,
        "tone":             {"seconds": tone_secs, "pitch": tone_pitch, "usual_without_wheeze": TONE_USUAL},
        "spec":             spec,
        "gradcam":          generate_gradcam(probe, target_label=label),
    }

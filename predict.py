"""
predict.py  —  inference on a single audio file (4-class ResNet18 + occlusion + Grad-CAM)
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf
import soxr
import torch
import torch.nn as nn
torch.set_num_threads(1)
from torchvision import models, transforms
from PIL import Image

log = logging.getLogger("echoassist")

# ── constants (must match prep.py exactly) ───────────────────────────────────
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
CONF_LOW      = 0.50    # below this the answer is still shown, but flagged as uncertain

# Signal quality limits. REFUSE = nothing breath-like to analyse.
# WARN = a real but rough recording: analyse it and say so.
# Measured on 49 genuine ICBHI recordings (14 patients): SNR never below 5.8 dB,
# clipping never above 4.7%. Steady noise and mains hum measure under 1 dB.
RMS_MIN_THR   = 0.008   # RMS below this = too quiet
SNR_REFUSE_DB = 3.0
SNR_WARN_DB   = 6.0
CLIP_REFUSE   = 0.10    # share of samples stuck at maximum amplitude
CLIP_WARN     = 0.01

# Absolute paths, so the app works no matter which folder it is started from.
BASE_DIR    = Path(__file__).resolve().parent
MODEL_FILES = [BASE_DIR / "model2.pth", BASE_DIR / "model.pth"]   # train2.py, then train.py

_MAGMA = plt.cm.magma  # colormap used by prep.py imsave

_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

_model      = None
_model_lock = threading.Lock()

# Every analysis runs on this one thread. They must not overlap (Grad-CAM hooks the shared
# model), and PyTorch keeps about 16 MB for each thread that has ever run the model, so
# letting every web request use its own thread runs a 512 MB server out of memory.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis")


class ModelNotReady(RuntimeError):
    """There is no usable trained model. Never fall back to an untrained one."""


# ── model loading ─────────────────────────────────────────────────────────────
def _load_model() -> nn.Module:
    global _model
    if _model is None:
        with _model_lock:   # visitors arriving together must not each load their own copy
            if _model is None:
                _model = _read_model()
    return _model


def _read_model() -> nn.Module:
    path = next((p for p in MODEL_FILES if p.exists()), None)
    if path is None:
        raise ModelNotReady("No trained model found. Put model2.pth or model.pth next to "
                            "predict.py, or run train2.py to create one.")

    try:
        state     = torch.load(path, map_location="cpu", weights_only=True)
        n_batches = int(state["bn1.num_batches_tracked"])
        n_out     = state["fc.weight"].shape[0]
    except Exception as exc:
        raise ModelNotReady(f"{path.name} could not be read. It may be damaged or incomplete, "
                            "so copy it again from the computer it was trained on.") from exc

    # Batch-norm layers count the batches they were trained on. Zero means the file
    # holds random starting weights, whose predictions are meaningless.
    if n_batches == 0:
        raise ModelNotReady(f"{path.name} has never been trained (random weights). "
                            "Replace it with the file produced by train.py or train2.py.")
    if n_out != len(CLASSES):
        raise ModelNotReady(f"{path.name} has {n_out} outputs, but train.py and train2.py "
                            f"produce {len(CLASSES)} ({', '.join(CLASSES)}).")

    with torch.device("meta"):   # layout only, so no second 45 MB copy is created and discarded
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    m.load_state_dict(state, assign=True)
    m.eval()
    m.requires_grad_(False)   # Grad-CAM needs gradients of the picture, not 11 million weights
    log.info("Loaded trained model %s", path.name)
    return m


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


def _audio_to_tensor(y: np.ndarray) -> torch.Tensor:
    mel    = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS,
                                             n_fft=N_FFT, hop_length=HOP_LENGTH)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    img    = np.flipud(mel_db)

    lo, hi  = img.min(), img.max()
    img_01  = (img - lo) / (hi - lo) if hi > lo else np.zeros_like(img)

    rgba = _MAGMA(img_01)
    rgb  = (rgba[:, :, :3] * 255).astype(np.uint8)
    return _TRANSFORM(Image.fromarray(rgb)).unsqueeze(0)


def _infer(tensor: torch.Tensor) -> np.ndarray:
    """Probability of each class, in CLASSES order. Softmax, matching how the model was trained."""
    with torch.no_grad():
        return torch.softmax(_load_model()(tensor), dim=1)[0].numpy()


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
    cycle = _pad_or_trim(y, CYCLE_SAMPLES)
    probs = _infer(_audio_to_tensor(cycle))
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
    starts = _window_starts(len(y))
    probs  = np.array([_infer(_audio_to_tensor(_pad_or_trim(y[s : s + CYCLE_SAMPLES], CYCLE_SAMPLES)))
                       for s in starts])
    cycles = [(s / SR, min(s / SR + CYCLE_SECS, duration), CLASSES[int(p.argmax())])
              for s, p in zip(starts, probs)]

    mean_probs = probs.mean(axis=0)
    top_idx    = int(mean_probs.argmax())
    label      = CLASSES[top_idx]
    confidence = float(mean_probs[top_idx])

    notes = [signal_note] if signal == "warn" else []
    if confidence < CONF_LOW:
        notes.append(f"Low model score ({confidence:.0%}). Treat this result as uncertain.")

    # ── explain the window that supports the answer most ─────────────────
    best   = int(probs[:, top_idx].argmax())
    start  = starts[best]
    offset = start / SR
    audio  = y[start : start + CYCLE_SAMPLES]
    probe  = _pad_or_trim(audio, CYCLE_SAMPLES)

    # Occlusion: mute one second at a time and see how far the score falls
    heatmap_timeline = []
    for k in range(int(np.ceil(len(audio) / SR))):
        muted = probe.copy()
        muted[k * SR : (k + 1) * SR] = 0.0
        drop = float(probs[best, top_idx] - _infer(_audio_to_tensor(muted))[top_idx])
        heatmap_timeline.append((offset + k, min(offset + k + 1, duration), drop))

    t0, t1, best_drop = max(heatmap_timeline, key=lambda seg: seg[2])
    evidence_regions  = [seg for seg in heatmap_timeline if seg[2] >= max(best_drop * 0.5, 0.01)]

    mel  = librosa.feature.melspectrogram(y=probe, sr=SR, n_mels=N_MELS,
                                           n_fft=N_FFT, hop_length=HOP_LENGTH)
    spec = librosa.power_to_db(mel, ref=np.max)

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
        "spec":             spec,
        "gradcam":          generate_gradcam(probe, target_label=label),
    }

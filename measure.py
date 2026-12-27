"""
measure.py  --  measures the sound itself: how sudden it is, and how steady its tones are.

The picture network (ResNet18) looks at a spectrogram. This file gives the model a second opinion
from plain measurements that a listener would recognise:

  * a wheeze is a steady tone    -> how long does a tone last, how far does it stick out, at what pitch?
  * a crackle is a sudden jump   -> how much louder is a moment than its surroundings, how often?

In cross-validation on patients it had never heard, a tiny network on these numbers found both sounds
better than the ResNet18 did. train3.py and the website call the same measure(), so they always agree.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d

SR    = 4000
BANDS = [(60, 150), (150, 300), (300, 600), (600, 1000), (1000, 1900)]   # Hz, for loudness and jumps
TONES = [(100, 250), (250, 500), (500, 900), (900, 1700)]                # Hz, for steady tones
ZOOMS = [(512, 128), (256, 64)]                                          # window and step: 128 ms and 64 ms windows
_EDGE = 400    # samples mirrored at both ends, so filtering does not invent jumps there


def _split(x: np.ndarray) -> np.ndarray:
    """The same sound in five frequency bands (smooth filters without delay)."""
    y    = np.pad(x, _EDGE, mode="reflect")
    f    = np.fft.rfftfreq(len(y), 1 / SR)
    with np.errstate(divide="ignore"):
        gain = np.stack([1 / (1 + ((f ** 2 - a * b) / np.maximum(f * (b - a), 1e-9)) ** 8) for a, b in BANDS])
    return np.fft.irfft(np.fft.rfft(y) * gain, n=len(y), axis=1)[:, _EDGE:-_EDGE]


def _longest(on: np.ndarray, pitch: np.ndarray) -> int:
    """Longest run of frames that all have a tone, where the pitch moves at most one step per frame."""
    linked = on[1:] & on[:-1] & (np.abs(np.diff(pitch)) <= 1)
    edges  = np.flatnonzero(np.diff(np.concatenate([[0], linked, [0]])))
    return int((edges[1::2] - edges[::2]).max() + 1) if len(edges) else int(on.any())


def measure(x: np.ndarray, names: bool = False):
    """5 seconds of audio at 4000 Hz -> 90 numbers. With names=True also returns what each one is."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < SR:                      # a single short breath: repeat it to fill one second
        x = np.resize(x, SR)
    out, label, seconds = [], [], len(x) / SR

    def add(value, name):
        out.append(value)
        label.append(name)

    # 1. Loudness and suddenness, band by band
    total = np.sqrt(np.mean(x ** 2)) + 1e-9
    for y, (a, b) in zip(_split(x), BANDS):
        band = f"{a}-{b} Hz"
        n    = len(y) // 20
        loud = np.sqrt(np.mean(y[:n * 20].reshape(n, 20) ** 2, axis=1)) + 1e-9      # one value every 5 ms
        jump = loud / uniform_filter1d(loud, 41, mode="reflect")                    # against the 200 ms around it
        slow = uniform_filter1d(loud, 101, mode="reflect")                          # follows the breathing
        half = np.lib.stride_tricks.sliding_window_view(y, 2000)[::1000]
        half = half - half.mean(axis=1, keepdims=True)
        spiky = np.log(np.mean(half ** 4, axis=1) / (np.mean(half ** 2, axis=1) ** 2 + 1e-18) + 1e-9)
        add(20 * np.log10(np.sqrt(np.mean(y ** 2)) / total + 1e-9), f"loudness, {band}")
        add(spiky.max(), f"spikiest half second, {band}")
        add(np.median(spiky), f"typical half second, {band}")
        add(np.log10(loud.max() / np.median(loud)), f"loudest moment against typical, {band}")
        add(np.percentile(jump, 99), f"sharpest jumps, {band}")
        for times in (2, 2.5, 3.5):
            add(np.count_nonzero(jump > times) / seconds, f"jumps of x{times} per second, {band}")
        high, low = np.percentile(slow, [90, 10])
        add(np.log10(high / low), f"breathing contrast, {band}")

    # 2. Steady tones, at two time zooms
    for window, step in ZOOMS:
        padded = np.pad(x, window // 2, mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(padded, window)[::step] * np.hanning(window)
        f      = np.fft.rfftfreq(window, 1 / SR)
        power  = np.abs(np.fft.rfft(frames, axis=1)).T + 1e-7
        db     = 20 * np.log10(power)
        wide, near = (25, 5) if window == 512 else (13, 3)
        around = (wide * uniform_filter1d(db, wide, axis=0) - near * uniform_filter1d(db, near, axis=0)) / (wide - near)
        sticks_out = np.where(db > db[f >= 100].max() - 50, db - around, 0)         # dB above its neighbours in pitch
        for a, b in TONES:
            rows  = sticks_out[(f >= a) & (f < b)]
            best  = rows.max(axis=0)
            pitch = rows.argmax(axis=0)
            where = f"{a}-{b} Hz, {window * 1000 // SR} ms window"
            for limit in (9, 13):
                on = best > limit
                add(_longest(on, pitch) * step / SR, f"longest steady tone ({limit} dB), {where}")
                add(on.mean(), f"share of time with a tone ({limit} dB), {where}")
            add(np.percentile(best, 90), f"tone strength, {where}")
        if window == 512:
            energy = np.sum(power[f >= 100] ** 2, axis=1)

    # 3. Overall colour of the sound
    pitch, reach = np.fft.rfftfreq(512, 1 / SR), np.cumsum(energy) / energy.sum()
    pitch = pitch[pitch >= 100]
    for q in (0.25, 0.5, 0.75, 0.9):
        add(np.log(pitch[np.searchsorted(reach, q)]), f"{q:.0%} of the energy is below this pitch (log)")
    add(np.log(np.exp(np.mean(np.log(energy + 1e-12))) / energy.mean()), "how noise-like")

    values = np.nan_to_num(np.array(out, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return (values, label) if names else values


NAMES = measure(np.zeros(SR), names=True)[1]     # what each of the 90 numbers is


def longest_tone(numbers: np.ndarray) -> tuple[float, str]:
    """For the explanation on the website: how long the longest steady tone lasts, and in which pitch range."""
    wanted = "longest steady tone (13 dB), "
    return max((float(v), n[len(wanted):].split(",")[0]) for v, n in zip(numbers, NAMES)
               if n.startswith(wanted) and "64 ms" in n)

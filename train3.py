"""
train3.py  --  trains model3.pth, the model the website uses.

Two experts, trained separately. The website adds up their evidence (see predict.listen):
  * the picture network: a ResNet18 that looks at the mel spectrogram, as in August
  * the measurement network: a tiny network on the numbers from measure.py

What is different from train2.py
  1. The measurements. In cross-validation they found both sounds better than the ResNet18 did.
  2. The picture network learns from random 5-second pieces of recordings, because that is what
     the website analyses. train.py and train2.py learned from single breaths.
  3. For each example it picks a sound type, then a patient, then a place in a recording.
     Otherwise a few patients with hundreds of breaths would dominate.
  4. Half of the examples are two recordings laid over each other. A crackle on top of a
     wheeze makes a real "both", which is the rarest class.
  5. Both also learn from SPRSound: children, recorded with a different stethoscope. When the
     measurement network learned from adults only, 85% of normal children's recordings were
     called abnormal.
  6. The test patients are looked at after training has finished. Settings were chosen by
     cross-validation on the training patients. (train2.py kept the epoch that scored best on
     the test patients, which makes a score look better than it is.)

Audio reading, pictures and measurements come from predict.py and measure.py, so training and
the website cannot drift apart.

Data
  data/ICBHI_final_database/    same folder prep.py uses
  data/SPRSound/                git clone https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound data/SPRSound
  data/KAUH/                    optional, only for testing: the .wav files of
                                https://data.mendeley.com/datasets/jwyy9np4gv/3

Run
  python train3.py              trains, tests, and writes model3.pth and confusion_matrix.png
  python train3.py --test       only tests the model3.pth that is already there
"""
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

import predict as P
from measure import measure
from predict import BASE_DIR, CLASSES, CYCLE_SAMPLES as BLOCK, SR

# ── settings ──────────────────────────────────────────────────────────────────
ICBHI_DIR  = BASE_DIR / "data" / "ICBHI_final_database"
SPR_DIR    = BASE_DIR / "data" / "SPRSound"
KAUH_DIR   = BASE_DIR / "data" / "KAUH"
START_FROM = ("https://github.com/huggingface/pytorch-image-models/releases/download/"
              "v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth")   # ResNet18 trained on ImageNet photos
EPOCHS, STEPS, BATCH = 8, 150, 32
LR, WEIGHT_DECAY     = 3e-4, 1e-2
SHARE_CHILDREN       = 0.4    # how much the children count, in every class
SHARE_OVERLAID       = 0.5
SHARE_BREATHS        = 0.3    # single breaths, padded with silence; the rest are 5 s pieces
SEED                 = 42     # also gives the same 26 test patients as prep.py

# How the website adds up the two opinions. Chosen by cross-validation on the training patients.
PICTURE_SHARE = 0.5           # the picture network counts half as much as the measurements
LIMITS        = (0.0, -0.2)   # added to the evidence for (crackle, wheeze)

# The website's sample recordings of these patients must stay new to the model
DEMO_PATIENTS = {"156", "205", "206", "210"}

NAME = {(0, 0): "normal", (1, 0): "crackle", (0, 1): "wheeze", (1, 1): "both"}


# ── data ──────────────────────────────────────────────────────────────────────
def as_record(path: Path, patient: str, device: str, breaths: list) -> dict:
    """Audio exactly as the website prepares it, kept as 16-bit numbers to save memory."""
    y = P._read_audio(str(path))
    y = np.round(y / (np.abs(y).max() + 1e-9) * 32767).astype(np.int16)
    return dict(name=path.stem, patient=patient, device=device, audio=y, breaths=breaths)


def load_icbhi() -> list[dict]:
    out = []
    for wav in sorted(ICBHI_DIR.glob("*.wav")):
        rows = [line.split() for line in wav.with_suffix(".txt").read_text().splitlines()]
        breaths = [(float(a), float(b), int(c), int(w)) for a, b, c, w in (r[:4] for r in rows if len(r) >= 4)]
        out.append(as_record(wav, wav.stem.split("_")[0], wav.stem.split("_")[-1], breaths))
    return out


def load_sprsound() -> list[dict]:
    """Children's recordings. Low-pitched wheezes (rhonchi) count as wheezes."""
    kinds = {"Normal": (0, 0), "Fine Crackle": (1, 0), "Coarse Crackle": (1, 0),
             "Wheeze": (0, 1), "Rhonchi": (0, 1), "Wheeze+Crackle": (1, 1)}
    labels = {j.stem: j for j in SPR_DIR.glob("BioCAS*/**/*.json")}
    out = []
    for wav in sorted(SPR_DIR.glob("BioCAS*/**/*.wav")):
        info = json.loads(labels[wav.stem].read_text()) if wav.stem in labels else {}
        events = info.get("event_annotation", [])
        if not events or info.get("record_annotation") == "Poor Quality" or any(e["type"] not in kinds for e in events):
            continue
        rec = as_record(wav, "S" + wav.stem.split("_")[0], "Yunting",
                        [(float(e["start"]) / 1000, float(e["end"]) / 1000, *kinds[e["type"]]) for e in events])
        out.append(rec | {"year": wav.relative_to(SPR_DIR).parts[0][-4:]})
    return out


def load_kauh() -> list[dict]:
    """Adults from a hospital in Jordan, one label per recording. Never used for training.
    Each patient was saved with three filters. Only the widest one (E) is used."""
    out = []
    for wav in sorted(KAUH_DIR.glob("**/*.wav")):
        if not (m := re.match(r"EP(\d+)_[^,]*,([^,]*),", wav.name)):
            continue
        code    = m[2].upper().split()
        crackle = int("C" in code or any(c.startswith("CREP") for c in code))    # "Crep" = crackles
        wheeze  = int("W" in code)
        if code == ["N"] or crackle or wheeze:
            rec = as_record(wav, "K" + m[1], "KAUH", [])
            out.append(rec | {"breaths": [(0.0, len(rec["audio"]) / SR, crackle, wheeze)]})
    return out


def test_patients(recs: list[dict]) -> set[str]:
    """The same patient-level split as prep.py."""
    ids = sorted({r["patient"] for r in recs})
    random.Random(SEED).shuffle(ids)
    return set(ids[int(len(ids) * 0.8):])


def label_of(breaths: list, t0: float, t1: float):
    """Sounds present between t0 and t1. A breath counts if at least half a second of it is inside."""
    inside = [b for b in breaths if min(t1, b[1]) - max(t0, b[0]) >= min(0.5, (b[1] - b[0]) * 0.9)]
    return (int(any(b[2] for b in inside)), int(any(b[3] for b in inside))) if inside else None


def cut(rec: dict, start: int, end: int) -> np.ndarray:
    """At most 5 s of a recording."""
    return rec["audio"][start:min(end, start + BLOCK)].astype(np.float32) / 32767


class Examples:
    """Balanced training examples without end."""

    def __init__(self, recs: list[dict], rng: random.Random):
        self.rng = rng
        self.places = {c: {} for c in CLASSES}    # class -> patient -> ([5 s pieces], [breaths])
        for r in recs:
            secs = len(r["audio"]) / SR
            for t in np.arange(0, max(0, secs - 5) + 1e-6, 0.25):
                if (lab := label_of(r["breaths"], t, min(t + 5, secs))) is not None:
                    self._add(lab, r, 0, int(t * SR), int(t * SR) + BLOCK)
            for a, b, crackle, wheeze in r["breaths"]:
                if b - a >= 0.2:
                    self._add((crackle, wheeze), r, 1, int(a * SR), int(b * SR))
        self.patients = {c: list(self.places[c]) for c in CLASSES}
        self.weights  = {c: self._weights(c) for c in CLASSES}

    def _add(self, lab, rec, kind, start, end):
        self.places[NAME[lab]].setdefault(rec["patient"], ([], []))[kind].append((rec, start, end))

    def _weights(self, c):
        """Between "every patient equal" and "every second equal". Children get the same share of
        every class, so which data set a recording came from gives nothing away. A group with
        fewer than 15 patients for a class gets less, so nobody is repeated too often."""
        w     = np.array([math.sqrt(len(self.places[c][p][0]) + 1) for p in self.patients[c]])
        child = np.array([p.startswith("S") for p in self.patients[c]])
        for group, share in ((child, SHARE_CHILDREN), (~child, 1 - SHARE_CHILDREN)):
            if group.any():
                w[group] *= share * min(1, group.sum() / 15) / w[group].sum()
        return w.tolist()

    def _one(self, c):
        pieces, breaths = self.places[c][self.rng.choices(self.patients[c], self.weights[c])[0]]
        use_breath = (breaths and self.rng.random() < SHARE_BREATHS) or not pieces
        return P._pad_or_trim(cut(*self.rng.choice(breaths if use_breath else pieces)), BLOCK)   # silence at the end

    def next(self) -> tuple[np.ndarray, int]:
        rng = self.rng
        c = rng.choice(CLASSES)
        if rng.random() >= SHARE_OVERLAID:
            return self._one(c), CLASSES.index(c)
        if c == "both" and rng.random() < 0.5:
            first, second = "crackle", "wheeze"
        else:
            first  = c
            second = rng.choice(CLASSES if c == "both" else ["normal"] if c == "normal" else ["normal", "normal", c])
        a, b  = self._one(first), self._one(second)
        level = np.sqrt((a ** 2).mean() + 1e-9) / np.sqrt((b ** 2).mean() + 1e-9)
        x = a + b * level * 10 ** (rng.uniform(-6, 3) / 20)
        return (x / (np.abs(x).max() + 1e-9)).astype(np.float32), CLASSES.index(c)


def spec_augment(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Hide 1-2 frequency bands and 1-2 moments of each picture, as in train2.py."""
    for one in img:
        for _ in range(rng.randint(1, 2)):
            n = rng.randint(1, 8);  at = rng.randint(0, 64 - n);  one[:, at:at + n] = 0
        for _ in range(rng.randint(1, 2)):
            n = rng.randint(1, 15); at = rng.randint(0, 157 - n); one[:, :, at:at + n] = 0
    return img


# ── training ──────────────────────────────────────────────────────────────────
def start_network() -> nn.Module:
    net = models.resnet18(weights=None)
    net.load_state_dict(torch.hub.load_state_dict_from_url(START_FROM, map_location="cpu", check_hash=True, progress=False,
                                                           weights_only=False))   # official file, checksum verified
    net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
    return net


def train_pictures(recs: list[dict]) -> dict:
    """Trains the ResNet18. Returns the running average of the network's weights, which is steadier than the last step."""
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    examples = Examples(recs, rng)
    net = start_network().to(memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * STEPS, pct_start=0.2)
    average = {k: v.detach().clone() for k, v in net.state_dict().items()}

    for epoch in range(1, EPOCHS + 1):
        t, total = time.time(), 0.0
        for _ in range(STEPS):
            batch = [examples.next() for _ in range(BATCH)]
            audio = torch.stack([torch.roll(torch.from_numpy(a), rng.randint(-SR // 2, SR // 2)) for a, _ in batch])
            image = spec_augment(P.pictures(audio), rng).to(memory_format=torch.channels_last)
            loss  = F.cross_entropy(net(image), torch.tensor([c for _, c in batch]), label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.item()
            for k, v in net.state_dict().items():
                average[k] = average[k] * 0.99 + v * 0.01 if v.is_floating_point() else v.clone()
        print(f"Epoch {epoch}/{EPOCHS}  loss={total / STEPS:.3f}  [{time.time() - t:.0f}s]", flush=True)
    return average


def train_measurements(recs: list[dict], networks: int = 6, steps: int = 720, batch: int = 256) -> dict:
    """Trains the tiny networks (90 measurements -> 32 -> crackle?, wheeze?). Nearly all of the time goes into measuring."""
    x, y, who = [], [], []
    for r in recs:
        audio  = r["audio"].astype(np.float32) / 32767
        starts = P._window_starts(len(audio))
        starts = starts + [s + BLOCK // 2 for s in starts if s + BLOCK // 2 + BLOCK <= len(audio)]    # and half-way pieces
        for s in starts:
            if (lab := label_of(r["breaths"], s / SR, min(s + BLOCK, len(audio)) / SR)) is not None:
                x.append(measure(audio[s:s + BLOCK])); y.append(lab); who.append(r["patient"])
    x, y, who = np.array(x), np.array(y, dtype=bool), np.array(who)
    child  = np.array([p.startswith("S") for p in who])
    groups = [(g, share) for g, share in ((child, SHARE_CHILDREN), (~child, 1 - SHARE_CHILDREN)) if g.any()]

    # The usual range of every number, for adults or children. The website also uses it to notice unfamiliar recordings.
    low  = np.min([np.percentile(x[g], 1, axis=0) for g, _ in groups], axis=0)
    high = np.max([np.percentile(x[g], 99, axis=0) for g, _ in groups], axis=0)
    x    = x.clip(low, high)
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-6
    x    = torch.tensor((x - mean) / std, dtype=torch.float32)

    # "Sound" and "no sound" count the same, and nobody dominates by having many pieces
    _, person, count = np.unique(who, return_inverse=True, return_counts=True)
    each    = 1 / np.sqrt(count[person])
    weights = np.zeros(y.shape)
    for t in (0, 1):
        for g, share in groups:
            for sound in (True, False):
                rows = g & (y[:, t] == sound)
                weights[rows, t] = share * each[rows] / each[rows].sum()
    weights = torch.tensor(weights * len(y) / weights.sum(axis=0), dtype=torch.float32)
    target  = torch.tensor(y, dtype=torch.float32)

    nets = []
    for seed in range(networks):
        torch.manual_seed(seed)
        net   = nn.Sequential(nn.Dropout(0.1), nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Dropout(0.4), nn.Linear(32, 2))
        opt   = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=steps)
        for _ in range(steps):
            i    = torch.randint(len(x), (batch,))
            loss = (F.binary_cross_entropy_with_logits(net(x[i]), target[i], reduction="none") * weights[i]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        nets.append(net)
    print(f"Measurement network trained on {len(x)} pieces from {len(count)} patients", flush=True)
    stack = lambda layer, part: torch.stack([getattr(n[layer], part).detach() for n in nets])
    as_t  = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)
    return {"low": as_t(low), "high": as_t(high), "mean": as_t(mean), "std": as_t(std),
            "w1": stack(1, "weight"), "b1": stack(1, "bias"), "w2": stack(4, "weight"), "b2": stack(4, "bias"),
            "picture_share": as_t(PICTURE_SHARE), "limits": as_t(LIMITS)}


# ── testing, through the website's own code ───────────────────────────────────
def score(truth: list[int], probs: np.ndarray) -> dict:
    y, guess = np.array(truth), probs.argmax(axis=1)
    table = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)     # row = the truth, column = the answer
    np.add.at(table, (y, guess), 1)
    right     = table.diagonal()
    recall    = right / table.sum(axis=1).clip(1)
    precision = right / table.sum(axis=0).clip(1)
    f1        = 2 * precision * recall / (precision + recall).clip(1e-9)
    normal    = CLASSES.index("normal")
    abnormal  = [i for i in range(len(CLASSES)) if i != normal]
    return {"n": len(y), "table": table, "accuracy": right.sum() / len(y), "macro_recall": recall[table.sum(axis=1) > 0].mean(),
            "icbhi_score": (recall[normal] + right[abnormal].sum() / table[abnormal].sum()) / 2,
            "classes": {c: (precision[i], recall[i], f1[i]) for i, c in enumerate(CLASSES)}}


def test(recs: list[dict], only_whole: bool = False) -> dict:
    """The scores for each way of cutting up the recordings."""
    pieces, breaths, whole = ([], []), ([], []), ([], [])
    for r in recs:
        found = []
        for s in P._window_starts(len(r["audio"])):
            lab = label_of(r["breaths"], s / SR, min(s + BLOCK, len(r["audio"])) / SR)
            p   = P.listen(cut(r, s, s + BLOCK))
            found.append(p)
            if lab is not None:
                pieces[0].append(CLASSES.index(NAME[lab])); pieces[1].append(p)
        for a, b, crackle, wheeze in r["breaths"]:
            if not only_whole and int(b * SR) > int(a * SR):
                breaths[0].append(CLASSES.index(NAME[(crackle, wheeze)]))
                breaths[1].append(P.listen(cut(r, int(a * SR), int(b * SR))))
        whole[0].append(CLASSES.index(NAME[(int(any(b[2] for b in r["breaths"])), int(any(b[3] for b in r["breaths"])))]))
        whole[1].append(np.mean(found, axis=0))
    out = {"whole recordings": score(whole[0], np.array(whole[1]))}
    if not only_whole:
        out |= {"5-second pieces": score(pieces[0], np.array(pieces[1])), "single breaths": score(breaths[0], np.array(breaths[1]))}
    right = np.array(whole[1]).argmax(axis=1) == np.array(whole[0])
    where = np.array([r["device"] for r in recs])
    out["whole recordings"]["devices"] = {d: (right[where == d].mean(), (where == d).sum()) for d in sorted(set(where))}
    return out


def show(title: str, result: dict) -> None:
    print(f"\n{title}")
    for what, s in result.items():
        print(f"  {what} ({s['n']}): accuracy {s['accuracy']:.3f}, macro-recall {s['macro_recall']:.3f}, ICBHI score {s['icbhi_score']:.3f}")
        for c, (precision, recall, f1) in s["classes"].items():
            print(f"      {c:8s} precision {precision:.3f}   recall {recall:.3f}   F1 {f1:.3f}")
        if len(s.get("devices", {})) > 1:
            print("      by stethoscope: " + ", ".join(f"{d} {share:.0%} of {n} right" for d, (share, n) in s["devices"].items()))
    sys.stdout.flush()


def draw(table: np.ndarray, title: str, path: Path) -> None:
    """Confusion matrix as a picture. The Streamlit dashboard shows it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    share = table / table.sum(axis=1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{share[i, j]:.0%}\n({table[i, j]})", ha="center", va="center", color="white" if share[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("What the model said")
    ax.set_ylabel("What it really was")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    torch.set_num_threads(int(os.environ.get("THREADS", max(1, os.cpu_count() // 2))))
    adults   = load_icbhi()
    children = load_sprsound() if SPR_DIR.exists() else []
    held_out     = test_patients(adults)
    new_children = {r["patient"] for r in children if r["year"] == "2025"}

    if "--test" not in sys.argv:
        if not children:
            print("data/SPRSound not found: training on ICBHI only. Expect a clearly weaker model.")
        learn = [r for r in adults if r["patient"] not in held_out | DEMO_PATIENTS] + \
                [r for r in children if r["patient"] not in new_children]
        assert not {r["patient"] for r in learn} & (held_out | new_children), "a test patient leaked into training"
        print(f"Training on {len({r['patient'] for r in learn})} patients", flush=True)
        tiny    = train_measurements(learn)
        picture = train_pictures(learn)
        torch.save({"picture": {k: v.half() if v.is_floating_point() else v for k, v in picture.items()}, "measurements": tiny,
                    "info": {"trained_by": "train3.py", "date": time.strftime("%Y-%m-%d"), "classes": list(CLASSES)}}, P.MODEL_FILE)
        print(f"Saved {P.MODEL_FILE.name} ({P.MODEL_FILE.stat().st_size / 1e6:.0f} MB)")

    P._model = None    # load the file the way the website does, then test that
    exams = {f"ICBHI: {len(held_out)} patients never heard in training": [r for r in adults if r["patient"] in held_out],
             f"SPRSound 2025: {len(new_children)} children never heard in training": [r for r in children if r["year"] == "2025"],
             "KAUH: adults from another country, never used in training": load_kauh() if KAUH_DIR.exists() else []}
    for title, recs in exams.items():
        if recs:
            result = test(recs, only_whole=recs[0]["device"] == "KAUH")   # KAUH has one label per recording
            show(title, result)
            if title.startswith("ICBHI"):
                whole = result["whole recordings"]
                draw(whole["table"], f"{whole['n']} recordings of {len(held_out)} patients the model never heard", BASE_DIR / "confusion_matrix.png")


if __name__ == "__main__":
    main()

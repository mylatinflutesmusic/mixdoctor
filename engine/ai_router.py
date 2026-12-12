"""Learned instrument router for the Andean tonal pool.

Stage 2 of the Andean Stem Splitter is a hand-written router (``router.py``)
that decides, frame by frame, which instrument class owns a time-frequency
bin.  This module is the learned alternative: a small convolutional network
that predicts a per-bin ownership mask for the five tonal instruments plus a
residual class, directly from a log-mel magnitude spectrogram.

Why a learned mask and not another rule: the hand-written router can only
combine the cues somebody thought of (band peakiness, flux, air ratio) with
weights somebody tuned.  The network sees the same spectrogram but learns the
combination jointly, over a 25-bin by 25-frame receptive field, so it can use
attack shape, partial spacing, breath-noise colour and register together.  It
is trained on ``tests/andean_synth.py``, a randomised synthesiser of the five
instruments, and its training targets are the true per-instrument spectra of
those synthetic mixtures (ideal ratio masks).

Inference is deliberately dependency-light: the weights are a plain
``torch.save`` state dict next to this file, and the model is evaluated in
chunks so a four-minute song does not need hundreds of megabytes of
activations.  If torch or the weights are missing, ``load_model`` returns
``None`` and ``router.route_tonal_pool`` falls back to the heuristic path.
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
MODEL_FILE = os.path.join(MODEL_DIR, "ai_router.pt")
META_FILE = os.path.join(MODEL_DIR, "ai_router.json")

# Must match router.N_FFT / router.HOP: the masks are applied to that STFT.
N_FFT = 2048
HOP = N_FFT // 2
MEL_BANDS = 128

CLASSES = ("quena", "sampona", "charango", "guitar", "violin", "rest")
TONAL_CLASSES = CLASSES[:-1]

# How much of the final mask comes from the learned router (0 = the old
# hand-written router, 1 = the network alone).  Chosen on a held-out synthetic
# corpus and checked against the real recording; see README.
DEFAULT_WEIGHT = 0.80


#-----------------------------------------------------------------------------
# features
#-----------------------------------------------------------------------------
def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_matrix(sr: int, bands: int = MEL_BANDS,
               fmin: float = 30.0, fmax: float | None = None) -> np.ndarray:
    """Triangular mel filters, each normalised to sum to one.

    Normalised rows make a mel coefficient a weighted *average* magnitude, so
    masks can be projected back to linear bins by the same weights.
    """
    fmax = sr / 2.0 if fmax is None else min(fmax, sr / 2.0)
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / sr)
    edges = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax),
                                   bands + 2))
    W = np.zeros((bands, freqs.size), dtype=np.float32)
    for i in range(bands):
        lo, centre, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - lo) / max(centre - lo, 1e-9)
        down = (hi - freqs) / max(hi - centre, 1e-9)
        w = np.clip(np.minimum(up, down), 0.0, None).astype(np.float32)
        total = float(w.sum())
        W[i] = w / total if total > 0 else w
    return W


def logmel_features(mono_mag: np.ndarray, W: np.ndarray) -> np.ndarray:
    """(frames, bins) magnitude -> (frames, bands) normalised log-mel.

    The only global normalisation is a per-clip scalar (the median log value),
    which removes loudness without removing the spectral shape that carries
    the timbre.
    """
    mel = mono_mag @ W.T
    feat = np.log1p(mel * 1000.0)
    feat = feat - float(np.median(feat))
    return feat.astype(np.float32)


#-----------------------------------------------------------------------------
# model
#-----------------------------------------------------------------------------
def build_model():
    """Tiny fully-convolutional mask predictor: (1,bands,T) -> (6,bands,T)."""
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(1, 24, 5, padding=2), nn.BatchNorm2d(24), nn.ReLU(),
        nn.Conv2d(24, 24, 5, padding=2), nn.BatchNorm2d(24), nn.ReLU(),
        nn.Conv2d(24, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
        nn.Conv2d(16, len(CLASSES), 1),
    )


def load_model(path: str = MODEL_FILE, device: str = "cpu"):
    """Load the trained weights, or return None if they are not installed."""
    if not os.path.isfile(path):
        return None
    try:
        import torch
    except Exception:
        return None
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model()
        model.load_state_dict(blob["state_dict"])
        model.to(device).eval()
        bands = int(blob.get("bands", MEL_BANDS))
        sr = int(blob.get("sr", 44100))
        return {"model": model, "bands": bands, "sr": sr,
                "mel": mel_matrix(sr, bands), "device": device,
                "meta": {k: v for k, v in blob.items() if k != "state_dict"}}
    except Exception:
        return None


def predict_masks(mono_mag: np.ndarray, sr: int, bundle: dict,
                  chunk: int = 512, context: int = 24) -> dict[str, np.ndarray]:
    """Per-class mask at mel resolution: name -> (frames, bands) in [0, 1].

    The six classes include ``rest``; the five instrument masks plus ``rest``
    sum to one per time-frequency cell.
    """
    import torch

    W = bundle["mel"]
    feat = logmel_features(mono_mag, W)
    n_frames, bands = feat.shape
    out = np.zeros((len(CLASSES), bands, n_frames), dtype=np.float32)
    model = bundle["model"]

    with torch.no_grad():
        for start in range(0, n_frames, chunk):
            stop = min(n_frames, start + chunk)
            lo = max(0, start - context)
            hi = min(n_frames, stop + context)
            seg = torch.from_numpy(
                np.ascontiguousarray(feat[lo:hi].T[None, None]))
            probs = torch.softmax(model(seg), dim=1)[0].numpy()
            a = start - lo
            out[:, :, start:stop] = probs[:, :, a:a + (stop - start)]

    return {name: out[i].T for i, name in enumerate(CLASSES)}


def upsample(mask_mel: np.ndarray, W: np.ndarray) -> np.ndarray:
    """(frames, bands) -> (frames, linear bins) by the same triangular weights."""
    covered = W.sum(axis=0)
    scale = np.maximum(covered, 0.05)
    out = (mask_mel @ W) / scale[None, :]
    out[:, covered <= 1e-4] = 0.0
    return out.astype(np.float32)


def describe() -> dict:
    """Training metadata for the bundled model (empty if not installed)."""
    if not os.path.isfile(META_FILE):
        return {}
    try:
        with open(META_FILE, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}

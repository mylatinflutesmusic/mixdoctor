"""Andean instrument router.

Stage 2 of the Andean Stem Splitter engine.

A generic neural separator (HTDemucs) knows about ``vocals``, ``drums``,
``bass``, ``guitar`` and ``other``.  Andean ensemble recordings put quenas,
samponas (zamponas), charangos, violins and nylon guitars mostly inside
``other``/``guitar``, which is not useful when you need one track per
instrument.

This module takes that tonal pool and routes it to instrument classes.  The
pool is polyphonic, so a single detected fundamental cannot describe it (in a
real ensemble the loudest partial often belongs to the bass while the lead
flute sits an octave or two above).  Instead every class is described by
statistics measured *inside its own register*:

* band emphasis - a log-frequency "home turf" around the geometric centre of
  the instrument's fundamental range, so wide-range instruments (violin) do not
  claim the whole spectrum equally against narrow ones (quena);
* tonality - how peaky versus flat the magnitude spectrum is in that band
  (bowed and blown instruments: narrow partials; percussion and noise: flat);
* articulation - spectral flux in that band (plucked charango/guitar: strong
  attacks and fast decay; quena/violin: sustained);
* air - the 2-8 kHz noise ratio of the whole frame, the signature of a blown
  flute and the main cue separating quena from violin.

Per-bin masks additionally follow spectral peaks (a partial mask that does not
need a fundamental), and the masks are normalised per time-frequency bin so the
stems sum back to the input exactly.  This is a DSP/heuristic router, not a
trained network: accuracy on dense unison playing, heavy reverb or badly
balanced live recordings is inherently limited, and the constants below are the
tuning surface for a given repertoire.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

N_FFT = 2048
HOP = N_FFT // 2
_EPS = 1e-10

# Fundamental ranges in Hz used to define each class' register.
RANGES = {
    "quena": (320.0, 1350.0),      # G3 - A5 (players reach a bit higher)
    "sampona": (480.0, 1800.0),    # G4 - B6, pan flute
    "charango": (240.0, 2300.0),   # E4 - C7 with re-entrant tuning
    "guitar": (70.0, 950.0),       # E2 - E5, nylon or steel
    "violin": (180.0, 3200.0),     # G3 - E7
}

TONAL_STEMS = ("quena", "sampona", "charango", "guitar", "violin")

#--- tuning surface -----------------------------------------------------------
# Measured on a real Andean ensemble recording (246 s, 44.1 kHz stereo) by
# replaying stage 2 from cached HTDemucs stems; see README "Verification
# state" for the full table.  Energy share of the tonal pool and the largest
# pairwise waveform correlation between stems (high |r| = the same audio in
# two stems):
#
#   setting                                 max |r|   quena   sampona
#   SHARPEN 1.6, BIN_POWER 1, air abs.      0.851     1.0 %    1.0 %
#   AIR_RELATIVE + BIN_POWER 3 (default)    0.619     5.1 %    1.3 %
#   + BIN_POWER 6                           0.331     7.1 %    0.8 %
#   + BIN_POWER 3, WEIGHT_SMOOTH 9          0.675     2.6 %    0.8 %
#
# So BIN_POWER 6 trades sampona for almost half the duplication, and temporal
# smoothing trades flutes for a ~15 % flicker reduction - both were rejected.
#
# SHARPEN      exponent on the per-frame class propensities.  Higher makes the
#              winning class dominate a frame instead of several classes
#              sharing it (shared frames are what makes stems duplicate each
#              other's audio).
# AIR_RELATIVE judge breath noise by how airy a frame is *relative to the rest
#              of this recording*.  An absolute 2-8 kHz share assumes the mix
#              keeps its top octaves, which band-limited or codec'd material
#              does not, and then every frame reads as "not airy" and the
#              flute classes collapse to their floor.
# BIN_POWER    exponent on the per-bin competition.  1.0 shares every bin in
#              proportion to the class weights; higher values approach
#              winner-take-all, so a bin belongs to one instrument only.
# WEIGHT_SMOOTH  temporal smoothing of the class weights, in frames (one
#              frame = 23 ms).  Sharp per-bin competition makes bin ownership
#              flip from frame to frame, which is audible as roughness; the
#              instrument that owns a passage does not change every 23 ms.
# BAND_HI_MULT how far above its playing range a class keeps claiming
#              harmonics.  An instrument's partials run far above its
#              fundamental range (a quena at 500 Hz has harmonics past 4 kHz);
#              cutting them off makes the stem dull and dumps the top of the
#              spectrum into the residual.
SHARPEN = 1.6
AIR_RELATIVE = True
BIN_POWER = 3.0
WEIGHT_SMOOTH = 1
BAND_HI_MULT = 1.45

# How much of each bin's ownership comes from the learned router in
# ``ai_router.py`` instead of the hand-written cues above.  0 is the old
# behaviour, 1 is the network alone; 0.8 was the best held-out setting (and
# the best real-track duplication), see tests/eval_ai_router.py.  Missing
# weights fall back to 0 automatically.
AI_WEIGHT = 0.80


#-----------------------------------------------------------------------------
# spectral transforms
#-----------------------------------------------------------------------------

def _window(n: int = N_FFT) -> np.ndarray:
    """Periodic Hann window (exact COLA at 50% hop)."""
    k = np.arange(n, dtype=np.float32)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * k / n)).astype(np.float32)


def stft(x: np.ndarray, n_fft: int = N_FFT, hop: int = HOP) -> np.ndarray:
    """x: (channels, samples) -> complex64 (channels, frames, bins)."""
    if x.ndim == 1:
        x = x[None, :]
    w = _window(n_fft)
    pad = n_fft // 2
    n = x.shape[1]
    mode = "reflect" if n > n_fft else "constant"
    xp = np.pad(x, ((0, 0), (pad, pad)), mode=mode)
    n_frames = 1 + (xp.shape[1] - n_fft) // hop
    xp = xp[:, : n_fft + (n_frames - 1) * hop]
    out = np.empty((x.shape[0], n_frames, n_fft // 2 + 1), dtype=np.complex64)
    for c in range(x.shape[0]):
        view = np.lib.stride_tricks.sliding_window_view(xp[c], n_fft)[::hop]
        out[c] = np.fft.rfft(view[:n_frames] * w, axis=-1).astype(np.complex64)
    return out


def _overlap_add(frames: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Vectorised overlap-add of (C, F, n_fft) time frames at 50% hop."""
    n_ch, n_frames, n = frames.shape
    h = hop
    out = np.zeros((n_ch, n_frames * h + (n - h)), dtype=np.float32)
    for c in range(n_ch):
        out[c, : n_frames * h] += frames[c, :, :h].reshape(-1)
        out[c, h: h + n_frames * h] += frames[c, :, h:].reshape(-1)
    return out


def istft(X: np.ndarray, n_fft: int = N_FFT, hop: int = HOP,
          length: int | None = None) -> np.ndarray:
    """X: (channels, frames, bins) -> (channels, samples).

    Hann analysis with rectangular synthesis at 50% hop sums to unity inside
    the signal, but the first and last frames are only partially overlapped.
    Dividing by the measured window-sum envelope keeps the reconstruction
    exact at the boundaries too.
    """
    frames = np.fft.irfft(X, n=n_fft, axis=-1).astype(np.float32)
    n_ch, n_frames, n = frames.shape
    y = _overlap_add(frames, n_fft, hop)

    window = _window(n_fft)
    env = _overlap_add(np.tile(window, (1, n_frames, 1)), n_fft, hop)[0]
    y /= np.maximum(env[None, :], 0.05)

    pad = n_fft // 2
    y = y[:, pad:]
    if length is not None:
        if y.shape[1] < length:
            y = np.pad(y, ((0, 0), (0, length - y.shape[1])))
        y = y[:, :length]
    return y


#-----------------------------------------------------------------------------
# timbre statistics
#-----------------------------------------------------------------------------

def _smooth(a: np.ndarray, size: int) -> np.ndarray:
    if size <= 1 or a.size == 0:
        return a
    return ndimage.uniform_filter1d(a.astype(np.float32), size=size, mode="nearest")


def _norm01(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if a.size == 0:
        return a
    lo, hi = np.percentile(a, 5), np.percentile(a, 95)
    if hi - lo < _EPS:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def _band_slice(freqs: np.ndarray, lo: float, hi: float):
    return (freqs >= lo * 0.9) & (freqs <= min(hi * 3.2, freqs[-1]))


def _band_stats(mag: np.ndarray, freqs: np.ndarray, lo: float, hi: float):
    """Tonality, flatness and articulation measured inside one register."""
    sel = _band_slice(freqs, lo, hi)
    band = mag[:, sel]
    if band.size == 0:
        zeros = np.zeros(mag.shape[0], dtype=np.float32)
        return zeros, zeros + 1.0, zeros
    total = band.sum(axis=1) + _EPS
    mean = band.mean(axis=1) + _EPS
    peakiness = band.max(axis=1) / mean
    flatness = np.exp(np.mean(np.log(band + 1e-8), axis=1)) / mean
    diff = np.abs(np.diff(band, axis=0, prepend=band[:1]))
    flux = _smooth(diff.sum(axis=1) / total, 5)
    return (_norm01(peakiness), _norm01(flatness), _norm01(flux))


def _air_ratio(mag: np.ndarray, freqs: np.ndarray,
               relative: bool = False) -> np.ndarray:
    """Fraction of frame energy in the 2-8 kHz band that is noise-like.

    With ``relative`` the result is rank-normalised across the recording, so
    it answers "which frames are breathier than the others" instead of "is
    this frame absolutely airy" (see AIR_RELATIVE).
    """
    air = (freqs >= 2000.0) & (freqs <= 8000.0)
    if not air.any():
        return np.zeros(mag.shape[0], dtype=np.float32)
    air_energy = mag[:, air].sum(axis=1)
    total = mag.sum(axis=1) + _EPS
    share = _smooth(np.clip(air_energy / total, 0.0, 1.0), 5)
    return _norm01(share) if relative else share


def _frame_weights(mag: np.ndarray, freqs: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame propensity of every instrument class, in [0, 1]."""
    stats = {name: _band_stats(mag, freqs, *RANGES[name]) for name in TONAL_STEMS}
    peak_q = {k: v[0] for k, v in stats.items()}
    flat_q = {k: v[1] for k, v in stats.items()}
    flux_q = {k: v[2] for k, v in stats.items()}

    air = _air_ratio(mag, freqs, relative=AIR_RELATIVE)
    tonal = {k: np.clip(1.0 - flat_q[k], 0.0, 1.0) for k in TONAL_STEMS}
    sustain = {k: np.clip(1.0 - flux_q[k], 0.0, 1.0) for k in TONAL_STEMS}
    attack = flux_q

    def bl(*values):
        out = values[0].copy()
        for v in values[1:]:
            out *= v
        return np.clip(out, 0.0, 1.0)

    weights = {
        # Blown: tonal, sustained, airy. Quena sits lower and sustains longer.
        "quena": bl(tonal["quena"], 0.35 + 0.65 * sustain["quena"],
                    0.30 + 0.70 * air, 0.55 + 0.45 * peak_q["quena"]),
        # Pan flute: tonal and airy but articulated in short notes, higher.
        "sampona": bl(tonal["sampona"], 0.45 + 0.55 * attack["sampona"],
                      0.35 + 0.65 * air, 0.55 + 0.45 * peak_q["sampona"]),
        # Bowed: tonal and sustained, essentially no breath noise.
        "violin": bl(tonal["violin"], 0.30 + 0.70 * sustain["violin"],
                     1.0 - 0.65 * air, 0.55 + 0.45 * peak_q["violin"]),
        # Plucked: strong attacks, fast decay; charango is the brighter one.
        "charango": bl(0.25 + 0.75 * attack["charango"],
                       0.35 + 0.65 * peak_q["charango"]),
        "guitar": bl(0.25 + 0.75 * attack["guitar"],
                     0.35 + 0.65 * peak_q["guitar"]),
    }
    if WEIGHT_SMOOTH > 1:
        weights = {k: _smooth(v, WEIGHT_SMOOTH) for k, v in weights.items()}
    # Sharpen so the best matching class clearly dominates a frame.
    return {k: (v ** SHARPEN).astype(np.float32) for k, v in weights.items()}


def _band_weight(freqs: np.ndarray, lo: float, hi: float,
                 feather: float = 0.45, sigma: float = 1.15,
                 hi_mult: float | None = None) -> np.ndarray:
    """Band weight per bin: hard edges plus a log-frequency emphasis.

    ``hi_mult`` overrides how far past ``hi`` the hard upper edge sits, which
    is what lets a class keep its harmonics (see BAND_HI_MULT).
    """
    f = np.asarray(freqs, dtype=np.float32)
    lo_edge = lo * (1.0 - feather) + 20.0
    hi_edge = hi * (hi_mult if hi_mult is not None else (1.0 + feather))
    up = np.clip((f - lo_edge) / max(lo - lo_edge, 1.0), 0.0, 1.0)
    down = np.clip((hi_edge - f) / max(hi_edge - hi, 1.0), 0.0, 1.0)
    hard = np.minimum(up, down)
    centre = float(np.sqrt(lo * hi))
    octaves = np.log2(np.maximum(f, 1.0) / centre)
    emphasis = np.exp(-0.5 * (octaves / sigma) ** 2).astype(np.float32)
    return (hard * emphasis).astype(np.float32)


def _peak_gate(mag: np.ndarray) -> np.ndarray:
    """Partial mask without a fundamental: high on spectral peaks.

    Works for polyphonic material, where any single f0 estimate is wrong.
    """
    local_max = ndimage.maximum_filter1d(mag, size=5, axis=1)
    return np.clip(mag / (local_max + _EPS), 0.0, 1.0).astype(np.float32)


#-----------------------------------------------------------------------------
# routing
#-----------------------------------------------------------------------------

def route_tonal_pool(pool: np.ndarray, sr: int, out_paths: dict,
                     progress=None, ai_weight: float | None = None,
                     ai_bundle=None) -> dict[str, str]:
    """Split a stereo tonal pool into Andean instrument stems.

    ``out_paths`` maps stem name -> wav path; a ``'_residual'`` entry receives
    everything no class claims.  Returns the paths written.  The stems sum back
    to ``pool``.

    With ``ai_weight > 0`` the per-bin ownership is a blend of the hand-written
    propensity and the learned mask from ``ai_router`` (see ``AI_WEIGHT``).  The
    blend happens in mask space, so the stems still sum to the pool exactly.
    """
    import soundfile as sf

    pool = np.asarray(pool, dtype=np.float32)
    if pool.ndim == 1:
        pool = pool[None, :]
    if pool.shape[0] == 1:
        pool = np.vstack([pool, pool])
    length = pool.shape[1]

    X = stft(pool)
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / sr).astype(np.float32)

    if progress:
        progress(0.05, "analysing timbre")

    mono_mag = np.abs(X.mean(axis=0)).astype(np.float32)
    raw_weights = _frame_weights(mono_mag, freqs)
    peak_gate = _peak_gate(mono_mag)

    # Learned router: predict per-bin instrument masks and blend them with the
    # heuristic propensity below.  A missing model or a load failure degrades
    # to the heuristic path rather than failing the split.
    ai_masks = None
    ai_mel = None
    if ai_weight is None:
        ai_weight = AI_WEIGHT
    if ai_weight > 0.0:
        try:
            import ai_router
            if ai_bundle is None:
                ai_bundle = ai_router.load_model()
            if ai_bundle is not None:
                if progress:
                    progress(0.10, "learned router")
                ai_masks = ai_router.predict_masks(mono_mag, sr, ai_bundle)
                ai_mel = ai_bundle["mel"]
            else:
                ai_weight = 0.0
        except Exception:
            ai_masks, ai_mel, ai_weight = None, None, 0.0
    del mono_mag

    # Classes compete per frame: absolute propensities would let the residual
    # keep most of the pool whenever no single instrument scores high all the
    # time, which is the normal case in an ensemble.
    total_weight = np.zeros_like(next(iter(raw_weights.values())))
    for value in raw_weights.values():
        total_weight += value
    active = total_weight > 1e-6
    safe_total = np.maximum(total_weight, _EPS)
    weights = {name: np.where(active, value / safe_total, 0.0).astype(np.float32)
               for name, value in raw_weights.items()}

    bands = {name: _band_weight(freqs, *RANGES[name], hi_mult=BAND_HI_MULT)
             for name in TONAL_STEMS}
    # Tonal classes follow partials; plucked classes keep their broadband attack.
    gate_mix = {"quena": 0.85, "sampona": 0.90, "violin": 0.85,
                "charango": 0.55, "guitar": 0.55}

    n_frames, n_bins = X.shape[1], X.shape[2]

    def propensity(name: str) -> np.ndarray:
        """Per-bin claim of one class: frame weight x band x partial gate."""
        gate = gate_mix[name] * peak_gate + (1.0 - gate_mix[name])
        return weights[name][:, None] * bands[name][None, :] * gate

    # How much of each bin the classes claim at all (gates and bands, before
    # the frame weights): the residual only receives bins no class covers
    # (reverb tails, noise, registers outside every instrument).
    coverage = np.zeros((n_frames, n_bins), dtype=np.float32)
    for name in TONAL_STEMS:
        gate = gate_mix[name] * peak_gate + (1.0 - gate_mix[name])
        coverage += bands[name][None, :] * gate
    np.clip(coverage, 0.0, 1.0, out=coverage)

    # The competition denominator is accumulated class by class: holding all
    # five (frames x bins) planes at once costs hundreds of MB on a long song,
    # and BIN_POWER > 1 needs another full-size copy.
    denom = np.zeros_like(coverage)
    for name in TONAL_STEMS:
        part = propensity(name)
        if BIN_POWER != 1.0:
            np.power(part, BIN_POWER, out=part)
        denom += part
    del part

    written: dict[str, str] = {}
    total_units = len(TONAL_STEMS) + 1
    masks_sum = np.zeros_like(coverage)
    for i, name in enumerate(TONAL_STEMS):
        part = propensity(name)
        if BIN_POWER != 1.0:
            np.power(part, BIN_POWER, out=part)
        part /= np.maximum(denom, _EPS)
        part *= coverage
        if ai_masks is not None:
            learned = ai_router.upsample(ai_masks[name], ai_mel)
            learned *= coverage
            part *= 1.0 - ai_weight
            learned *= ai_weight
            part += learned
            del learned
        masks_sum += part
        path = out_paths.get(name)
        if path:
            y = istft(X * part[None, :, :], length=length)
            sf.write(path, y.T, sr, subtype="FLOAT")
            written[name] = path
        if progress:
            progress(0.05 + 0.9 * (i + 1) / total_units, f"routing {name}")
    del part
    residual_mask = np.clip(1.0 - masks_sum, 0.0, 1.0)

    res_path = out_paths.get("_residual")
    if res_path:
        y = istft(X * residual_mask[None, :, :], length=length)
        sf.write(res_path, y.T, sr, subtype="FLOAT")
        written["_residual"] = res_path
        if progress:
            progress(0.97, "routing residual")

    del masks_sum, denom, coverage, X
    return written


def split_bombo(drums: np.ndarray, sr: int, bombo_path: str,
                percussion_path: str, progress=None) -> dict[str, str]:
    """Low-band bombo / membranophone split of the neural ``drums`` stem."""
    import soundfile as sf

    drums = np.asarray(drums, dtype=np.float32)
    if drums.ndim == 1:
        drums = drums[None, :]
    if drums.shape[0] == 1:
        drums = np.vstack([drums, drums])
    length = drums.shape[1]

    X = stft(drums)
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / sr).astype(np.float32)
    # Bombo drum: fundamental thump 45-190 Hz, a little shell around 250 Hz.
    low = _band_weight(freqs, 40.0, 190.0, feather=0.5, sigma=3.0)
    # Keep a narrow sliver of the body so the bombo is not a pure sine.
    low = np.clip(low + 0.25 * _band_weight(freqs, 190.0, 300.0, feather=0.6,
                                            sigma=3.0),
                  0.0, 1.0).astype(np.float32)
    mask = low[None, :]
    y_bombo = istft(X * mask, length=length)
    y_perc = istft(X * (1.0 - mask), length=length)

    sf.write(bombo_path, y_bombo.T, sr, subtype="FLOAT")
    sf.write(percussion_path, y_perc.T, sr, subtype="FLOAT")
    if progress:
        progress(0.98, "separating bombo")
    return {"bombo": bombo_path, "percussion": percussion_path}

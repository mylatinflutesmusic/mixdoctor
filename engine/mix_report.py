#!/usr/bin/env python3
"""Andean Mix Doctor - read a finished stereo song back like a mix engineer would.

The engine measures the record, then maps the measurements onto the choices that
made it sound the way it does: how loud and how squashed the master is, which EQ
moves are audible, how much reverb and what kind, which delays are in play, how
wide and how centred things sit, and which production fingerprints are left over.
Every sentence in the report is tied to a number in ``metrics.txt``.

Usage:
    python mix_report.py --input song.wav --output reports/20260101-120000 [--json]

Writes ``report.txt`` (what the plug-in shows), ``metrics.txt`` (key=value data
for the panel's graphs) and ``report.json`` (everything, for other tools).
"""

import argparse
import json
import math
import os
import sys

import numpy as np
from scipy import signal as sps
from scipy.ndimage import maximum_filter1d

EPS = 1e-20
WRAP = 92

BANDS = [25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630,
         800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000,
         10000, 12500, 16000]

OCTAVES = [125, 250, 500, 1000, 2000, 4000, 8000]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def db(x):
    """Power ratio in dB (mean squares, energies)."""
    return 10.0 * math.log10(max(float(x), EPS))


def db_arr(x):
    return 10.0 * np.log10(np.maximum(x, EPS))


def amp_db(x):
    """Amplitude (peak, RMS voltage) in dBFS."""
    return 20.0 * math.log10(max(float(x), 1e-12))


def emit(event, **kw):
    kw["event"] = event
    print(json.dumps(kw), flush=True)


def progress(pct, stage):
    emit("progress", pct=round(float(pct), 3), stage=stage)


def read_audio(path):
    import soundfile as sf
    data, sr = sf.read(path, always_2d=True, dtype="float64")
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return data[:, 0].copy(), data[:, 1].copy(), int(sr)


def frame_ms(x, sr, hop=0.010, win=0.030):
    """Mean square per frame."""
    h = max(1, int(round(hop * sr)))
    w = max(1, int(round(win * sr)))
    if len(x) < w:
        return np.array([max(float(np.mean(x * x)) if len(x) else 0.0, EPS)])
    c = np.concatenate(([0.0], np.cumsum(x * x)))
    idx = np.arange(0, len(x) - w + 1, h)
    return np.maximum((c[idx + w] - c[idx]) / w, EPS)


def frame_rms_db(x, sr, hop=0.010, win=0.030):
    return db_arr(frame_ms(x, sr, hop, win))


def biquad_high_shelf(fs, fc, gain_db, q):
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / fs
    alpha = math.sin(w0) / (2.0 * q)
    cw = math.cos(w0)
    sa = 2.0 * math.sqrt(a_lin) * alpha
    b0 = a_lin * ((a_lin + 1) + (a_lin - 1) * cw + sa)
    b1 = -2 * a_lin * ((a_lin - 1) + (a_lin + 1) * cw)
    b2 = a_lin * ((a_lin + 1) + (a_lin - 1) * cw - sa)
    a0 = (a_lin + 1) - (a_lin - 1) * cw + sa
    a1 = 2 * ((a_lin - 1) - (a_lin + 1) * cw)
    a2 = (a_lin + 1) - (a_lin - 1) * cw - sa
    return np.array([b0, b1, b2]) / a0, np.array([1.0, a1 / a0, a2 / a0])


def biquad_high_pass(fs, fc, q):
    w0 = 2.0 * math.pi * fc / fs
    alpha = math.sin(w0) / (2.0 * q)
    cw = math.cos(w0)
    b = np.array([(1 + cw) / 2, -(1 + cw), (1 + cw) / 2])
    a = np.array([1 + alpha, -2 * cw, 1 - alpha])
    return b / a[0], a / a[0]


def k_weight(x, fs):
    """BS.1770 K-weighting: +4 dB shelf at 1.5 kHz, 38 Hz high-pass."""
    b, a = biquad_high_shelf(fs, 1500.0, 4.0, 0.7071752369554196)
    y = sps.lfilter(b, a, x)
    b, a = biquad_high_pass(fs, 38.0, 0.5)
    return sps.lfilter(b, a, y)


def loudness_blocks(x, fs, block=0.4, hop=0.1):
    kw = k_weight(x, fs)
    h = max(1, int(block * fs))
    step = max(1, int(hop * fs))
    if len(kw) < h:
        return np.array([max(float(np.mean(kw * kw)), EPS)])
    c = np.concatenate(([0.0], np.cumsum(kw * kw)))
    idx = np.arange(0, len(kw) - h + 1, step)
    return np.maximum((c[idx + h] - c[idx]) / h, EPS)


def integrated_lufs(blocks):
    z = -0.691 + db_arr(blocks)
    keep = z > -70.0
    if not np.any(keep):
        return float("nan")
    rel = db_arr(np.mean(blocks[keep])) - 10.0
    keep2 = keep & (z > rel)
    if not np.any(keep2):
        return float("nan")
    return float(db(np.mean(blocks[keep2])) - 0.691)


def true_peak(x, fs):
    """4x oversampled peak, chunked so a full song never blows memory."""
    peak = 0.0
    n = int(3.0 * fs)
    pad = 64
    for start in range(0, len(x), n):
        chunk = x[max(0, start - pad):start + n + pad]
        if len(chunk) < 16:
            peak = max(peak, float(np.max(np.abs(chunk))) if len(chunk) else 0.0)
            continue
        up = sps.resample_poly(chunk, 4, 1)
        peak = max(peak, float(np.max(np.abs(up))))
    return peak


def welch_psd(x, fs):
    return sps.welch(x, fs=fs, nperseg=8192, noverlap=4096, detrend=False,
                     window="hann", scaling="density")


def band_levels(f, p, centres=BANDS):
    out = []
    for fc in centres:
        lo, hi = fc / 2.0 ** (1 / 6.0), fc * 2.0 ** (1 / 6.0)
        m = (f >= lo) & (f < hi)
        out.append(float(p[m].sum()) if np.any(m) else EPS)
    return db_arr(out)


def bandpass(x, fs, lo, hi, order=4):
    nyq = fs / 2.0
    hi = min(hi, nyq * 0.95)
    if lo >= hi:
        return np.zeros_like(x)
    sos = sps.butter(order, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    return sps.sosfiltfilt(sos, x)


def autocorr(a, max_lag):
    n = len(a)
    if n < 8:
        return np.zeros(max_lag + 1)
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    sp = np.fft.rfft(a - a.mean(), nfft)
    ac = np.fft.irfft(sp * np.conj(sp), nfft)[: max_lag + 1]
    return ac / (ac[0] + EPS)


def corr_at(a, b, lag):
    if lag == 0:
        a2, b2 = a, b
    elif lag > 0:
        a2, b2 = a[:-lag], b[lag:]
    else:
        a2, b2 = a[-lag:], b[:lag]
    n = min(len(a2), len(b2))
    if n < 16:
        return 0.0
    a2, b2 = a2[:n], b2[:n]
    a2 = a2 - a2.mean()
    b2 = b2 - b2.mean()
    den = math.sqrt(float(np.dot(a2, a2)) * float(np.dot(b2, b2)))
    if den < EPS:
        return 0.0
    return float(np.dot(a2, b2) / den)


def wrap_lines(lines, width=WRAP):
    out = []
    for raw in lines:
        if not raw:
            out.append("")
            continue
        indent = ""
        body = raw
        if raw.startswith("- "):
            indent, body = "  ", raw[2:]
        elif raw.startswith("  "):
            indent, body = "  ", raw[2:]
        words = body.split(" ")
        cur = ""
        first = True
        for w in words:
            candidate = w if not cur else cur + " " + w
            if len(candidate) > width and cur:
                out.append((indent if first else indent + "  ") + cur)
                first = False
                cur = w
            else:
                cur = candidate
        prefix = indent if first else indent + "  "
        if raw.startswith("- ") and first:
            prefix = "- "
        out.append(prefix + cur)
    return out


# ---------------------------------------------------------------------------
# measurements
# ---------------------------------------------------------------------------

def measure_loudness(L, R, fs):
    out = {}
    bl = loudness_blocks(L, fs) + loudness_blocks(R, fs)
    out["lufs"] = integrated_lufs(bl)
    short = loudness_blocks(L, fs, block=3.0, hop=0.5) + \
        loudness_blocks(R, fs, block=3.0, hop=0.5)
    st = -0.691 + db_arr(short)
    st = st[st > -70]
    if len(st) > 4:
        rel = float(np.percentile(st, 95)) - 20.0
        st = st[st > rel]
    out["short"] = st
    out["lra"] = float(np.percentile(st, 95) - np.percentile(st, 10)) if len(st) > 4 else 0.0
    out["tp"] = amp_db(true_peak(L, fs)) if len(L) else float("nan")
    out["sample_peak"] = amp_db(max(float(np.max(np.abs(L))), float(np.max(np.abs(R)))))
    rms = math.sqrt(float(np.mean(L * L + R * R)) / 2.0)
    out["rms_db"] = amp_db(rms)
    out["crest"] = out["sample_peak"] - out["rms_db"]
    out["plr"] = out["sample_peak"] - out["lufs"] if out["lufs"] == out["lufs"] else float("nan")
    return out


def measure_dynamics(L, R, fs):
    mono = 0.5 * (L + R)
    out = {}
    e_db = frame_rms_db(mono, fs, hop=0.05, win=0.05)
    out["range_db"] = float(np.percentile(e_db, 95) - np.percentile(e_db, 5))

    fast_db = frame_rms_db(mono, fs, hop=0.01, win=0.01)
    slow_db = frame_rms_db(mono, fs, hop=0.01, win=1.0)
    n = min(len(fast_db), len(slow_db))
    fast_db, slow_db = fast_db[:n], slow_db[:n]
    keep = slow_db > (np.percentile(slow_db, 99) - 35.0)
    slope = 1.0
    if np.count_nonzero(keep) > 200:
        x = slow_db[keep]
        y = fast_db[keep] - slow_db[keep]
        xm = x - x.mean()
        den = float(np.dot(xm, xm))
        if den > 1.0:
            slope = 1.0 + float(np.dot(xm, y - y.mean())) / den
        slope = max(-1.5, min(1.6, slope))
    out["transfer_slope"] = slope
    out["comp_ratio"] = 1.0 / slope if slope < 0.95 else 1.0

    bands = {"low": (50, 120), "mid": (300, 3000), "high": (6000, 12000)}
    ranges = {}
    for name, (lo, hi) in bands.items():
        be = frame_rms_db(bandpass(mono, fs, lo, hi), fs, 0.05, 0.05)
        ranges[name] = float(np.percentile(be, 95) - np.percentile(be, 10))
    out["band_ranges"] = ranges

    # Does the low end push the mids down?  (pumping / ducking)
    low = frame_rms_db(bandpass(mono, fs, 40.0, 120.0), fs, 0.02, 0.04)
    mid = frame_rms_db(bandpass(mono, fs, 1000.0, 4000.0), fs, 0.02, 0.04)
    n = min(len(low), len(mid))
    low, mid = low[:n], mid[:n]
    best_r, best_lag = 0.0, 0
    if n > 200:
        lo_m = low - low.mean()
        for lag_ms in range(-200, 401, 20):
            lag = int(round(lag_ms / 20.0))
            if lag >= 0:
                a = lo_m[: n - lag] if lag else lo_m
                b = mid[lag:]
            else:
                a = lo_m[-lag:]
                b = mid[:lag]
            m = min(len(a), len(b))
            if m < 64:
                continue
            a, b = a[:m], b[:m]
            b = b - b.mean()
            den = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
            if den < EPS:
                continue
            r = float(np.dot(a, b) / den)
            if r < best_r:
                best_r, best_lag = r, lag_ms
    out["pump_r"] = best_r
    out["pump_lag_ms"] = best_lag
    return out


def measure_spectrum(L, R, fs):
    mono = 0.5 * (L + R)
    side = 0.5 * (L - R)
    f, p = welch_psd(mono, fs)
    lv = band_levels(f, p)
    f2, p2 = welch_psd(side, fs)
    sv = band_levels(f2, p2)
    width = sv - lv

    x = np.log2(np.array(BANDS, dtype=float))
    m = (np.array(BANDS) >= 63) & (np.array(BANDS) <= 12500)
    slope, intercept = np.polyfit(x[m], lv[m], 1)
    resid = lv - (slope * x + intercept)

    out = {
        "bands_hz": BANDS,
        "band_db": [float(v) for v in lv],
        "width_db": [float(v) for v in width],
        "tilt_db_oct": float(slope),
        "eq_resid": [float(v) for v in resid],
    }

    # High-pass corner: the lowest band that sits 6 dB under the fitted trend.
    hpf = None
    for i, fc in enumerate(BANDS):
        if fc > 160:
            break
        if resid[i] < -6.0:
            hpf = float(fc)
            break
    if hpf is not None and hpf < 30.0:
        hpf = None   # band-edge rolloff, not a deliberate filter
    out["hpf_hz"] = hpf

    peak_groups, dip_groups = [], []
    i = 0
    while i < len(BANDS):
        if resid[i] > 1.5:
            j = i
            while j + 1 < len(BANDS) and resid[j + 1] > 1.5:
                j += 1
            k = i + int(np.argmax(resid[i:j + 1]))
            peak_groups.append((float(BANDS[k]), float(resid[k]),
                                float(BANDS[i]), float(BANDS[j])))
            i = j + 1
        else:
            i += 1
    i = 0
    while i < len(BANDS):
        if resid[i] < -1.5:
            j = i
            while j + 1 < len(BANDS) and resid[j + 1] < -1.5:
                j += 1
            k = i + int(np.argmin(resid[i:j + 1]))
            dip_groups.append((float(BANDS[k]), float(resid[k])))
            i = j + 1
        else:
            i += 1
    peak_groups.sort(key=lambda t: -t[1])
    dip_groups.sort(key=lambda t: t[1])
    out["peaks"] = [g for g in peak_groups if g[0] >= 40][:5]
    out["dips"] = [g for g in dip_groups if g[0] >= 40][:4]

    bw = np.array(BANDS)
    mid_mask = (bw >= 100) & (bw <= 8000)
    out["width_overall"] = float(np.median(width[mid_mask])) if np.any(mid_mask) else 0.0
    bass = bw <= 120
    out["width_bass"] = float(np.median(width[bass])) if np.any(bass) else 0.0
    air = bw >= 8000
    out["width_air"] = float(np.median(width[air])) if np.any(air) else 0.0
    return out


def measure_image(L, R, fs):
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)
    pm = float(np.mean(mid * mid))
    ps = float(np.mean(side * side))
    p_l = float(np.mean(L * L))
    p_r = float(np.mean(R * R))
    corr = 0.0
    if len(L) > 16 and float(np.std(L)) > EPS and float(np.std(R)) > EPS:
        corr = float(np.corrcoef(L, R)[0, 1])
    return {
        "width_db": db(ps) - db(pm),
        "mono_drop_db": db(pm) - db(0.5 * (p_l + p_r)),
        "corr": corr,
        "loudness_skew_db": db(p_r) - db(p_l),
    }


def measure_balance(L, R, fs):
    out = {}
    for name, (lo, hi) in {"low": (50, 150), "mid": (300, 3000),
                           "high": (6000, 12000)}.items():
        bl = bandpass(L, fs, lo, hi)
        br = bandpass(R, fs, lo, hi)
        out[name] = float(db(np.mean(br * br)) - db(np.mean(bl * bl)))
    return out


def find_onsets(env_db, rise=3.0, margin=6.0, max_n=90):
    d = np.diff(env_db, prepend=env_db[0])
    base = float(np.percentile(env_db, 35))
    cand = [i for i in range(8, len(env_db) - 8)
            if d[i] > rise and env_db[i] > base + margin]
    if len(cand) > max_n:
        cand = [cand[int(k * len(cand) / max_n)] for k in range(max_n)]
    return cand


def lag_curve(x, y, max_lag):
    """Normalised cross-correlation of x[t] with y[t+lag], via FFT."""
    n = len(x)
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    fx = np.fft.rfft(x, nfft)
    fy = np.fft.rfft(y, nfft)
    cc = np.fft.irfft(fx * np.conj(fy), nfft)[: max_lag + 1]
    ex = math.sqrt(float(np.dot(x, x)))
    ey = math.sqrt(float(np.dot(y, y)))
    if ex < EPS or ey < EPS:
        return np.zeros(max_lag + 1)
    return cc / (ex * ey)


def weighted_percentile(values, weights, pct):
    """Percentile that lets a long, well-behaved descent count for more."""
    if len(values) == 0:
        return float("nan")
    v = np.asarray(values, dtype=float)
    w = np.maximum(np.asarray(weights, dtype=float), 1e-6)
    order = np.argsort(v)
    v, w = v[order], w[order]
    c = np.cumsum(w) / np.sum(w)
    return float(v[min(int(np.searchsorted(c, pct / 100.0)), len(v) - 1)])


def weighted_median(pairs):
    """Median of (value, weight) pairs; pairs without a value are dropped."""
    pairs = [(v, w) for v, w in pairs if v == v]
    if not pairs:
        return float("nan")
    return weighted_percentile([v for v, _ in pairs], [w for _, w in pairs], 50.0)


def decay_runs(env_db, frame_s=0.010, look_s=1.5, min_len_s=0.15, min_drop_db=6.0,
               max_tail_db=55.0, min_r2=0.8, slope_lo=5.0, slope_hi=150.0):
    """Steady descents that sit below a recent peak - the reverb tail.

    The old test compared every frame with the median level of the whole song.
    A tail is always below that median, so on a wet track the test threw away
    exactly the stretches it was looking for and the report could not time a
    decay.  The reference here is the local peak over the last ``look_s``, so a
    short break in a dense arrangement still counts as an exposed tail.
    """
    n = len(env_db)
    if n < 40:
        return []
    win = max(4, int(round(look_s / frame_s)))
    below = env_db - maximum_filter1d(env_db, size=win, mode="nearest")
    runs = []
    i = 1
    while i < n - 4:
        if env_db[i] <= env_db[i - 1] + 0.5 and -max_tail_db <= below[i] <= -min_drop_db:
            j = i
            while (j + 1 < n and env_db[j + 1] <= env_db[j] + 0.5
                   and below[j + 1] >= -max_tail_db):
                j += 1
            length = (j - i + 1) * frame_s
            if length >= min_len_s and env_db[i - 1] - env_db[j] >= min_drop_db:
                seg = env_db[i:j + 1]
                t = np.arange(len(seg)) * frame_s
                slope, icpt = np.polyfit(t, seg, 1)
                tot = float(np.sum((seg - seg.mean()) ** 2))
                r2 = (1.0 - float(np.sum((seg - (slope * t + icpt)) ** 2)) / tot
                      if tot > 0 else 0.0)
                rate = -slope
                if slope_lo <= rate <= slope_hi and r2 >= min_r2:
                    runs.append((60.0 / rate, length))   # decay time, and how long it ran
            i = j + 1
        else:
            i += 1
    return runs


def direct_to_tail(env_db):
    """Tail level 200-600 ms after an attack, relative to the attack peak."""
    vals = []
    for i in find_onsets(env_db):
        head, tail = env_db[i:i + 4], env_db[i + 20:i + 60]
        if len(head) and len(tail) >= 20:
            vals.append(float(np.median(tail)) - float(np.max(head)))
    return float(np.median(vals)) if vals else float("nan")


def measure_reverb(L, R, fs):
    """Reverb amount, decay time, and how much to trust that time."""
    MID = (500, 1000, 2000)
    mono = 0.5 * (L + R)
    rt, drr, by_band = {}, {}, {}

    for fc in OCTAVES:
        env = frame_rms_db(bandpass(mono, fs, fc / 1.4, fc * 1.4), fs, 0.010, 0.030)
        if fc in MID:
            drr[fc] = direct_to_tail(env)
        by_band[fc] = decay_runs(env)
        # A note's own decay is faster than the room, so the slower descents are
        # the room; weight by length so a glimpsed one does not win.
        rt[fc] = weighted_percentile([r[0] for r in by_band[fc]],
                                     [r[1] for r in by_band[fc]], 80.0)

    def med(keys):
        return weighted_median([(rt[fc], max(sum(r[1] for r in by_band[fc]), 0.05))
                                for fc in keys])

    # A tail that shows only in the low bands (bombo, bass) still gives a time.
    keys = MID if any(rt[fc] == rt[fc] for fc in MID) else OCTAVES
    pool = [r for fc in keys for r in by_band[fc]]
    amb = [v for v in (drr[fc] for fc in MID) if v == v]
    result = {
        "rt": rt,
        "ambience_db": float(np.median(amb)) if amb else float("nan"),
        "rt_lf": med((125, 250)),
        "rt_hf": med((4000, 8000)),
        "tail_runs": len(pool),
        "exposed_s": float(sum(r[1] for r in pool)),
        "longest_s": float(max((r[1] for r in pool), default=0.0)),
        "rt_lo": weighted_percentile([r[0] for r in pool],
                                     [r[1] for r in pool], 30.0),
        "rt_hi": weighted_percentile([r[0] for r in pool],
                                     [r[1] for r in pool], 92.0),
    }
    # Every timed descent is a floor: a tail that runs on under the next note is
    # never followed to the end.  The headline is therefore the slowest of them
    # (the 92nd percentile), because the slowest descents are the room.  Taking
    # the middle of a set of floors understated a 3.5 s hall twice over: it read
    # 1.7 s and was named a plate.  The 30th-92nd spread is kept as the range.
    result["rt_mid"] = result["rt_hi"]

    # Confidence is about how much of the decay was actually followed.  Six
    # descents that each ran 0.2 s cannot pin a 3 s hall, however tidy the fits.
    rt_mid = result["rt_mid"]
    followed = (result["longest_s"] / rt_mid) if (rt_mid == rt_mid and rt_mid > 0) else 0.0
    if rt_mid != rt_mid or result["tail_runs"] < 2:
        conf = None
    elif result["tail_runs"] >= 6 and followed >= 0.8:
        conf = "high"
    elif result["tail_runs"] >= 5 and followed >= 0.35:
        conf = "medium"
    else:
        conf = "low"

    if conf is None:
        # Nothing could be followed.  The tail level measures how wet a mix is,
        # not how long its decay is: asked to invent a range from it, an older
        # build gave "2.5-4.5 s" to a 1.0 s hall and "1.2-2.4 s" to a dry mix
        # with no reverb at all.  So the report gives no time instead of one it
        # cannot support.
        result.update(rt_mid=float("nan"), rt_lo=float("nan"), rt_hi=float("nan"),
                      rt_source="unknown", rt_conf="low")
    else:
        result["rt_source"] = "measured"
        result["rt_conf"] = conf
        mids = [rt[fc] for fc in MID if rt[fc] == rt[fc]]
        if len(mids) >= 2:
            spread = (max(mids) - min(mids)) / max(float(np.median(mids)), 0.05)
            if spread > 0.6:
                result["rt_conf"] = {"high": "medium", "medium": "low",
                                     "low": "low"}[conf]

    if (result["ambience_db"] != result["ambience_db"]
            or len(mono) < 4.0 * fs):
        # No attacks at all (a drone), or a capture too short to hold a tail:
        # there is nothing to time and nothing to scale a tail by, so the report
        # claims nothing rather than guessing a range from a clip this short.
        result.update(rt_mid=float("nan"), rt_lo=float("nan"), rt_hi=float("nan"),
                      rt_source="unknown", rt_conf="low")

    # Pre-delay: back-extrapolate the decay line to the direct-sound level.
    sig = bandpass(mono, fs, 700.0, 4000.0)
    env = frame_rms_db(sig, fs, 0.004, 0.012)
    if len(env) > 100:
        d = np.diff(env, prepend=env[0])
        base = float(np.percentile(env, 35))
        cand = [i for i in range(10, len(env) - 60)
                if d[i] > 4.0 and env[i] > base + 6.0]
        if len(cand) > 60:
            step = len(cand) / 60.0
            cand = [cand[int(k * step)] for k in range(60)]
        vals = []
        for i in cand:
            start = int(i * 0.004 * fs)
            seg = sig[start:start + int(1.2 * fs)]
            if len(seg) < fs // 4:
                continue
            e = seg * seg
            if not np.any(e > 0):
                continue
            edc = np.cumsum(e[::-1])[::-1]
            edc_db = db_arr(edc / edc[0])
            rel = -edc_db
            i8 = int(np.searchsorted(rel, 8.0))
            i28 = int(np.searchsorted(rel, 28.0))
            if i28 - i8 < 20:
                continue
            t = np.arange(i8, i28) / fs
            m_, b_ = np.polyfit(t, edc_db[i8:i28], 1)
            if m_ >= -1.0:
                continue
            t0 = (0.0 - b_) / m_          # where the decay line reaches the peak
            vals.append(t0 * 1000.0)
        good = [v for v in vals if 2.0 <= v <= 200.0]
        if len(good) >= 3:
            result["predelay_ms"] = float(np.median(good))
            result["predelay_iqr"] = float(np.percentile(good, 75) -
                                          np.percentile(good, 25))
        else:
            result["predelay_ms"] = float("nan")
        result["predelay_n"] = len(good)
    else:
        result["predelay_ms"] = 0.0
        result["predelay_n"] = 0

    band = bandpass(mono, fs, 1000.0, 4000.0)
    env = frame_rms_db(band, fs, 0.005, 0.020)
    if len(env) > 400:
        e = env - np.convolve(env, np.ones(200) / 200.0, mode="same")
        result["env_kurtosis"] = float(np.mean((e - e.mean()) ** 4) /
                                      (np.var(e) ** 2 + EPS))
    else:
        result["env_kurtosis"] = 3.0
    return result


def band_frames(mono, fs, width=4096, hop_s=0.05):
    """Coarse band energies per frame, used to tell copies from new notes."""
    hop = max(1, int(hop_s * fs))
    n = max(0, (len(mono) - width) // hop + 1)
    out = np.zeros((n, len(BANDS)), dtype=np.float32)
    if n == 0:
        return out
    win = np.hanning(width)
    edges = []
    for fc in BANDS:
        edges.append((fc / 2 ** (1 / 6.0), fc * 2 ** (1 / 6.0)))
    freqs = np.fft.rfftfreq(width, 1.0 / fs)
    masks = [((freqs >= lo) & (freqs < hi)) for lo, hi in edges]
    chunk = 256
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        idx = np.arange(start, stop) * hop
        frames = mono[idx[:, None] + np.arange(width)[None, :]] * win
        mag = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        for b, mask in enumerate(masks):
            out[start:stop, b] = mag[:, mask].sum(axis=1)
    return out


def spectral_copy_score(frames, lag_frames):
    """How alike the spectrum is at t and t+lag (1 = identical shape)."""
    n = len(frames)
    if lag_frames <= 0 or n <= lag_frames + 8:
        return 0.0
    a = frames[: n - lag_frames]
    b = frames[lag_frames:]
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    good = (na > 0) & (nb > 0)
    if np.count_nonzero(good) < 8:
        return 0.0
    sim = np.sum(a[good] * b[good], axis=1) / (na[good] * nb[good])
    return float(np.median(sim))


def decimate(x, fs, factor=4):
    return sps.resample_poly(x, 1, factor), fs / float(factor)


def peak_prominence(curve, lag, half_width):
    lo = max(1, lag - half_width)
    hi = min(len(curve) - 1, lag + half_width)
    if hi - lo < 4:
        return 0.0
    around = np.concatenate((curve[lo:max(lo, lag - 3)], curve[min(hi, lag + 4):hi]))
    if around.size == 0:
        return 0.0
    return float(curve[lag] - np.median(around))


DELAY_BANDS = ((60.0, 250.0), (250.0, 1200.0), (1200.0, 5000.0))


def channel_link (a, b):
    """Correlation between the two channels: near 1 when both carry one signal."""
    n = min (len (a), len (b))
    if n < 64:
        return 0.0
    a = a[:n] - a[:n].mean ()
    b = b[:n] - b[:n].mean ()
    den = math.sqrt (float (np.dot (a, a)) * float (np.dot (b, b)))
    return float (np.dot (a, b) / den) if den > EPS else 0.0


def echo_routing (bL, bR, lag, link):
    """Work out how the repeats are routed from which delayed channel predicts
    each output channel.  Returns (kind, own_weight, other_weight, side,
    left_weight, right_weight)."""
    if link > 0.97:
        return "mono", 0.0, 0.0, "both", 0.0, 0.0
    if lag < 8 or len (bL) <= lag + 32:
        return "unknown", 0.0, 0.0, "both", 0.0, 0.0
    design = np.stack ([bL[:-lag], bR[:-lag]], 1)
    try:
        cL, _, _, _ = np.linalg.lstsq (design, bL[lag:], rcond=None)
        cR, _, _, _ = np.linalg.lstsq (design, bR[lag:], rcond=None)
    except np.linalg.LinAlgError:
        return "unknown", 0.0, 0.0, "both", 0.0, 0.0
    own_l = abs (float (cL[0]))
    own_r = abs (float (cR[1]))
    own = 0.5 * (own_l + own_r)
    other = 0.5 * (abs (float (cL[1])) + abs (float (cR[0])))
    total = own + other
    if total < 1e-3:
        return "unknown", 0.0, 0.0, "both", own_l, own_r
    imbalance = (other - own) / total
    side = "both"
    if imbalance < -0.35:
        if own_l > 2.0 * own_r + 0.02:
            side = "left"
        elif own_r > 2.0 * own_l + 0.02:
            side = "right"
    if imbalance > 0.35:
        kind = "ping-pong"
    elif imbalance > -0.35:
        kind = "mono"
    else:
        kind = "stereo"
    return kind, float (own), float (other), side, own_l, own_r


def measure_delay (L, R, fs):
    """Find a delayed copy of the mix.

    An echo repeats the wave in *every* band at one lag.  A note played again,
    a bass pedal or a strummed pattern repeats in one band only, which is how the
    decoys that used to be reported as echoes are rejected here.  The routing
    then comes from regressing each channel on its own and the other channel's
    delayed signal.
    """
    hop = 0.005
    dL = np.maximum (np.diff (frame_rms_db (L, fs, hop, 0.020), prepend=0.0), 0.0)
    dR = np.maximum (np.diff (frame_rms_db (R, fs, hop, 0.020), prepend=0.0), 0.0)
    dM = 0.5 * (dL + dR)
    result = {"candidates": [], "tempo": None, "period_ms": 0.0, "period_band": ""}

    n_frames = len (dM)
    if n_frames > 400:
        aco = autocorr (dM, min (int (1.3 / hop), n_frames - 64))
        lo = int (0.3 / hop)
        if len (aco) > lo + 8:
            lag_f = lo + int (np.argmax (aco[lo:]))
            if aco[lag_f] > 0.05:
                tempo = 60.0 / (lag_f * hop)
                while tempo < 50:
                    tempo *= 2.0
                while tempo > 200:
                    tempo /= 2.0
                result["tempo"] = tempo

    xL, xfs = decimate (L, fs, 4)
    xR, _ = decimate (R, fs, 4)
    max_lag = min (int (0.95 * xfs), len (xL) - 64)
    if max_lag < 64:
        return result

    same = []
    band_signals = []
    for lo_hz, hi_hz in DELAY_BANDS:
        bL = bandpass (xL, xfs, lo_hz, hi_hz)
        bR = bandpass (xR, xfs, lo_hz, hi_hz)
        band_signals.append ((bL, bR))
        same.append (0.5 * (lag_curve (bL, bL, max_lag) +
                            lag_curve (bR, bR, max_lag)))
    same = np.array (same)
    broadband = same.min (axis=0)          # needs the copy in every band

    min_lag = int (0.040 * xfs)
    peaks, _ = sps.find_peaks (broadband, height=0.08, distance=int (0.02 * xfs))
    scored = []
    for lag in peaks:
        if lag < min_lag or lag > max_lag - 2:
            continue
        value = float (broadband[lag])
        lo_i = max (min_lag, lag // 2)
        hi_i = min (max_lag, int (lag * 1.5))
        local = float (np.median (broadband[lo_i:hi_i])) if hi_i > lo_i else 0.0
        if value < 3.0 * max (local, 0.0) + 0.02:
            continue
        # Below 150 ms a note's own decay correlates with itself, so a short
        # repeat only counts when it is a clear copy rather than a smear.
        if lag < int (0.150 * xfs) and value < 0.20:
            continue
        if 2 * lag <= max_lag and broadband[2 * lag] > 0.80 * value:
            continue
        scored.append (lag)
    scored.sort (key=lambda lag: -broadband[lag])
    selected = []
    if scored:
        bL, bR = band_signals[1]           # mid band carries the routing best
        link = channel_link (bL, bR)
        best_lag = scored[0]
        best = float (broadband[best_lag])
        _, _, _, best_side, _, _ = echo_routing (bL, bR, best_lag, link)
        selected = [best_lag]
        for lag in scored[1:]:
            if len (selected) >= 2:
                break
            t_ms = lag / xfs * 1000.0
            if any (abs (t_ms - k / xfs * 1000.0) < 90.0 for k in selected):
                continue
            _, _, _, side, _, _ = echo_routing (bL, bR, lag, link)
            value = float (broadband[lag])
            # A second repeat is kept when it is nearly as strong, or when it
            # comes back at a different time on a different side.
            if value >= 0.75 * best or (side != best_side and side != "both"
                                        and value >= 0.45 * best):
                selected.append (lag)

    for lag in selected:
        t_ms = lag / xfs * 1000.0
        bL, bR = band_signals[1]           # mid band carries the routing best
        link = channel_link (bL, bR)
        kind, own, other, side, own_l, own_r = echo_routing (bL, bR, lag, link)
        value = float (broadband[lag])
        feedback = float ("nan")
        if 2 * lag <= max_lag and broadband[2 * lag] > 0.03:
            feedback = max (0.0, min (0.9, float (broadband[2 * lag]) / max (value, EPS)))
        result["candidates"].append ({
            "ms": float (t_ms), "kind": kind, "strength": value,
            "own": own, "other": other, "side": side,
            "own_left": float (own_l), "own_right": float (own_r),
            "link": float (link), "feedback": feedback,
            "bands": [float (same[i, lag]) for i in range (len (same))],
        })
    result["candidates"].sort (key=lambda c: -c["strength"])
    result["candidates"] = result["candidates"][:2]

    # The strongest single-band repeat, only used to explain the absence of an echo.
    if not result["candidates"]:
        low = same[0]
        peak_lags, _ = sps.find_peaks (low, height=0.25, distance=int (0.05 * xfs))
        peak_lags = [int (l) for l in peak_lags if l >= int (0.06 * xfs)]
        if len (peak_lags):
            lag = int (peak_lags[np.argmax (low[peak_lags])])
            result["period_ms"] = lag / xfs * 1000.0
            result["period_band"] = "low"
    return result


def measure_harmonics(L, R, fs):
    """Harmonic profile of sustained low-mid notes.

    A natural instrument already has strong harmonics, so this is only used as
    weak evidence for saturation: it reports the levels, not a verdict.
    """
    mono = 0.5 * (L + R)
    f, t, Z = sps.stft(mono, fs=fs, nperseg=4096, noverlap=3072, boundary=None)
    mag = np.abs(Z)
    freqs = f
    i_lo = int(np.searchsorted(freqs, 120.0))
    i_hi = int(np.searchsorted(freqs, 900.0))
    if i_hi <= i_lo + 4:
        return {"even_db": float("nan"), "odd_db": float("nan"), "n": 0}
    evens, odds = [], []
    step = max(1, mag.shape[1] // 300)
    for col in range(0, mag.shape[1], step):
        band = mag[i_lo:i_hi, col]
        k = int(np.argmax(band))
        p0 = float(band[k] ** 2)
        if p0 <= 0:
            continue
        if p0 < 4.0 * float(np.mean(band)) ** 2 + 1e-9:
            continue
        q = i_lo + k

        def at(mult):
            target = int(round(q * mult))
            if target <= 1 or target >= mag.shape[0] - 2:
                return 0.0
            return float(mag[target - 1:target + 2, col].max()) ** 2

        evens.append((at(2) + at(4)) / p0)
        odds.append((at(3) + at(5)) / p0)
    if not evens:
        return {"even_db": float("nan"), "odd_db": float("nan"), "n": 0}
    return {
        "even_db": db(float(np.median(evens))),
        "odd_db": db(float(np.median(odds))),
        "n": len(evens),
    }


def measure_clipping(L, R, fs):
    x = np.maximum(np.abs(L), np.abs(R))
    hot = x > 0.5      # -6 dBFS: only count flat tops up where sound actually is
    flat = 0
    for ch in (L, R):
        same = np.diff(ch) == 0.0
        same &= np.maximum(np.abs(ch[:-1]), np.abs(ch[1:])) > 0.5
        runs = np.diff(np.concatenate(([0], same.astype(np.int8), [0])))
        starts = np.flatnonzero(runs == 1)
        ends = np.flatnonzero(runs == -1)
        flat += int(np.count_nonzero((ends - starts) >= 4))
    return {
        "clip_pct": float(np.mean(x > 0.9995)) * 100.0,
        "flat_runs": flat,
        "hot_pct": float(np.mean(hot)) * 100.0,
    }


# ---------------------------------------------------------------------------
# interpretation
# ---------------------------------------------------------------------------

def f1(v, unit="", nd=1):
    if v is None or (isinstance(v, float) and v != v):
        return "n/a"
    return f"{v:.{nd}f}{unit}"


def eq_word(freq):
    if freq < 60:
        return "sub"
    if freq < 120:
        return "low end"
    if freq < 250:
        return "low-mids"
    if freq < 500:
        return "mud zone"
    if freq < 1000:
        return "body"
    if freq < 2500:
        return "upper mids"
    if freq < 5000:
        return "presence"
    if freq < 9000:
        return "sibilance"
    return "air"


def note_value(ms, tempo):
    if not tempo:
        return ""
    beat = 60000.0 / tempo
    for name, mult in (("1/4", 1.0), ("1/8", 0.5), ("1/8 dotted", 0.75),
                       ("1/16", 0.25), ("1/4 dotted", 1.5), ("1/2", 2.0)):
        if abs(ms - beat * mult) / (beat * mult) < 0.06:
            return name
    return ""


# Size classes, in seconds.  The caption is built from these, and the class is
# chosen by the same rt_mid the report prints, so the two can never disagree.
SIZE_BANDS = ((0.0, 0.4, "a tight room"),
              (0.4, 0.9, "a small room / short plate"),
              (0.9, 1.8, "a plate or chamber"),
              (1.8, 3.2, "a hall"),
              (3.2, None, "a large hall / cathedral"))


def size_name(rt):
    """The size class that holds this decay time.  The last class is open-ended,
    so this always returns one.

    The name is printed on its own: the measured spread is printed once, by
    section 4, so a caption can no longer quote a range that disagrees with it.
    """
    return next((band[2] for band in SIZE_BANDS if band[1] is None or rt < band[1]),
                SIZE_BANDS[-1][2])


def decay_phrase(rev):
    """Quote the decay.  A thin fit only gives a floor, so say "at least"."""
    value = f1(rev["rt_mid"], " s")
    return f"at least {value}" if rev["rt_conf"] == "low" else value


def reverb_label(rev):
    ambience = rev["ambience_db"]
    rt_mid = rev["rt_mid"]
    pre = rev["predelay_ms"]
    if ambience != ambience:
        amount = "unreadable"
        amount_text = "the post-attack energy could not be separated from the music."
    elif ambience > -9.0:
        amount = "very wet"
        amount_text = "the space is a main character in this mix."
    elif ambience > -11.0:
        amount = "clear ambience"
        amount_text = "one shared space is audible without swamping the parts."
    elif ambience > -14.0:
        amount = "moderate ambience"
        amount_text = "the mix is mostly dry with a controlled tail around the ensemble."
    elif ambience > -18.0:
        amount = "fairly dry"
        amount_text = "close mics dominate; the room is only a hint."
    else:
        amount = "dry, close"
        amount_text = "almost no tail between the notes - a tight, upfront sound."

    # A thin estimate still gets a caption, softened with "at least" by the
    # caller, because the caption now follows the number it sits next to.
    if rev["rt_source"] == "measured" and rt_mid > 0.0 and ambience > -11.0:
        size = size_name(rt_mid)
        hint = size
    else:
        size = None
        # Same rule where no caption is printed: the word still has to fit the
        # number the report gives, so take it from that number and not from the
        # ambience alone.  With no number there is no size to name.
        hint = size_name(rt_mid) if rt_mid == rt_mid else ""

    # The dark/bright read of the tail is printed once, by section 4, so the
    # verdict says nothing here that could name a different space.
    detail = amount_text
    if pre == pre and pre > 35.0:
        detail += " A long pre-delay keeps sources clear of the tail."
    return {"label": amount, "detail": detail, "size": size, "type_hint": hint}


def build_report(meta, loud, dyn, spec, rev, dly, harm, clip, img, bal, fs):
    lines = []

    def line(s=""):
        lines.append(s)

    def head(s):
        line()
        line("## " + s)

    def bullet(s):
        line("- " + s)

    line(f"{meta['name']}  .  {f1(meta['duration'], ' s')}  .  {fs} Hz  .  stereo")
    line("Measured from the finished mix. These are estimates from the audio")
    line("itself, not a session recall - confidence is noted where it matters.")

    # 1 -------------------------------------------------------------------
    head("1. THE SHORT VERSION")
    line(f"Master: {f1(loud['lufs'], ' LUFS')} integrated, "
         f"{f1(loud['lra'], ' LU')} loudness range, {f1(loud['tp'], ' dBTP')} true "
         f"peak, crest {f1(loud['crest'], ' dB')}.")
    if loud["lufs"] == loud["lufs"]:
        if loud["lufs"] > -10.0:
            line("A hot, competitive master: clearly limited, and the loudness does")
            line("part of the 'upfront' job.")
        elif loud["lufs"] > -14.0:
            line("Modern streaming loudness: pushed, but not crushed.")
        elif loud["lufs"] > -19.0:
            line("A moderately conservative master - dynamics are still visible.")
        else:
            line("A quiet, dynamic master: this is an open, un-crushed mix, so the")
            line("space and the arrangement carry the sound rather than limiting.")
    if rev["ambience_db"] == rev["ambience_db"]:
        space = (f"Space: {rev['label']}, "
                 f"{f1(rev['ambience_db'], ' dB', 0)} of tail energy")
        if rev["rt_source"] == "measured":
            space += f", decay {decay_phrase(rev)} ({rev['rt_conf']} confidence)"
        line(space + ".")
    if dly["candidates"]:
        c = dly["candidates"][0]
        nv = note_value(c["ms"], dly["tempo"])
        line(f"Echo: {c['kind']} delay near {f1(c['ms'], ' ms', 0)}"
             + (f" ({nv} at {f1(dly['tempo'], ' BPM', 1)})" if nv else "")
             + ".")
    else:
        line("Echo: no repeating delay pattern - space comes from reverb.")
    line(f"Image: {f1(img['width_db'], ' dB')} side-to-mid, correlation "
         f"{f1(img['corr'], '', 2)}.")
    line(f"Tone: {f1(spec['tilt_db_oct'], ' dB/octave')} tilt"
         + (f", high-passed near {spec['hpf_hz']:g} Hz" if spec["hpf_hz"] else "")
         + ".")

    # 2 -------------------------------------------------------------------
    head("2. LOUDNESS AND THE MASTER BUS   (high confidence)")
    bullet(f"Integrated loudness {f1(loud['lufs'], ' LUFS')}; short-term range "
           f"{f1(loud['lra'], ' LU')}.")
    bullet(f"Sample peak {f1(loud['sample_peak'], ' dBFS')}, true peak "
           f"{f1(loud['tp'], ' dBTP')}, RMS {f1(loud['rms_db'], ' dBFS')}, "
           f"crest {f1(loud['crest'], ' dB')}.")
    if loud["tp"] > -0.3:
        line("True peak at full scale means a limiter is holding the last dB; that")
        line("is the sound of peaks being squeezed rather than played.")
    if clip["flat_runs"] > 40 or clip["clip_pct"] > 0.02:
        line(f"{clip['flat_runs']} flat-topped runs and "
             f"{f1(clip['clip_pct'], ' %', 3)} of samples at full scale: clipping is")
        line("part of the sound, not an accident.")
    else:
        line("No flat-topping above -6 dBFS: the level was reached with a limiter or")
        line("simply by recording hot, not by clipping the converters.")
    if loud["plr"] == loud["plr"]:
        if loud["plr"] < 9.0:
            line(f"Peak-to-loudness {f1(loud['plr'], ' dB')} means the transients are")
            line("held down - a limiter working 3-6 dB.")
        elif loud["plr"] < 14.0:
            line(f"Peak-to-loudness {f1(loud['plr'], ' dB')}: moderate limiting.")
        else:
            line(f"Peak-to-loudness {f1(loud['plr'], ' dB')}: transients survive, so")
            line("the master was treated gently.")

    # 3 -------------------------------------------------------------------
    head("3. TONAL BALANCE / EQ CURVE   (medium-high confidence)")
    line(f"Average tilt {f1(spec['tilt_db_oct'], ' dB/octave')}. Deviations from that")
    line("smooth line are the engineer's EQ moves:")
    shown = False
    for fc, d, lo, hi in spec["peaks"][:4]:
        if d < 1.8:
            continue
        span = "shelf" if (lo <= 63 or hi >= 12500) else "bell"
        line(f"  +{d:.1f} dB {span} around {fc:g} Hz ({eq_word(fc)})")
        shown = True
    for fc, d in spec["dips"][:3]:
        if d > -1.8:
            continue
        line(f"  {d:.1f} dB dip around {fc:g} Hz ({eq_word(fc)})")
        shown = True
    if not shown:
        line("  No single move above 1.8 dB: the balance was left alone.")
    if spec["hpf_hz"]:
        line(f"High-pass near {spec['hpf_hz']:g} Hz: the sub-bass was cleared so the")
        line("bombo and bass could own the bottom without mud.")
    else:
        line("No clear high-pass: full-range low end was kept.")
    if spec["width_bass"] < -12:
        line(f"Below 120 Hz the sides sit {f1(spec['width_bass'], ' dB')}: the low end")
        line("was folded to mono - the usual trick for a solid bottom.")
    line("Reading: " + verdict_tone(spec))

    # 4 -------------------------------------------------------------------
    conf_title = {"high": "high confidence",
                  "medium": "medium confidence",
                  "low": "low confidence"}.get(rev["rt_conf"], "medium confidence")
    head(f"4. REVERB / SPACE   ({conf_title})")
    if rev["ambience_db"] == rev["ambience_db"]:
        line(f"Ambience: {f1(rev['ambience_db'], ' dB', 0)} of energy still present "
             "200-600 ms after attacks - the less negative, the more tail there is")
        line("between the notes. Below about -15 dB the mix is mostly close-mic'd.")
        if rev["rt_source"] == "measured":
            pct = 100.0 * rev["longest_s"] / rev["rt_mid"] if rev["rt_mid"] > 0 else 0.0
            line(f"Decay: {decay_phrase(rev)}, confidence {rev['rt_conf']}.")
            if rev['rt_hi'] - rev['rt_lo'] > 0.15 * max(rev['rt_mid'], 0.1):
                line(f"  The timed descents spread {f1(rev['rt_lo'], ' s')}-"
                     f"{f1(rev['rt_hi'], ' s')}; the headline is the slowest of them.")
            line(f"  {rev['tail_runs']} descents covering "
                 f"{f1(rev['exposed_s'], ' s')} of exposed tail; the longest followed "
                 f"{f1(rev['longest_s'], ' s')} ({pct:.0f}% of the headline).")
            if pct < 50.0 and rev["ambience_db"] > -14.0:
                line("  Read it as a lower bound: where the notes overlap, the tail")
                line("  could not be followed to the end, so the real decay may be")
                line("  longer than this number.")
            elif rev["ambience_db"] <= -14.0:
                line("  With this little tail the number describes the release of the")
                line("  notes, not a room; the verdict below is the space.")
            if rev["rt_lf"] == rev["rt_lf"] and rev["rt_hf"] == rev["rt_hf"]:
                line(f"  Bands: low {f1(rev['rt_lf'], ' s')}, high "
                     f"{f1(rev['rt_hf'], ' s')}.")
        else:
            line("Decay: not timed. Either the capture is under 4 s, or no break in")
            line("  the music was long enough to follow the tail. The ambience figure")
            line("  above is what was measured; this engine does not turn it into a")
            line("  decay time.")
        if rev["predelay_ms"] == rev["predelay_ms"]:
            line(f"Pre-delay / first reflection about "
                 f"{f1(rev['predelay_ms'], ' ms', 0)}.")
        else:
            line("Pre-delay could not be measured reliably.")
        sized = ("at least " + rev["size"]
                 if rev["size"] and rev["rt_conf"] == "low"
                 else rev["size"])
        line(f"Verdict: {rev['label']}"
             + (f" - {sized}" if sized else "") + ". " + rev["detail"])
        if (rev["rt_source"] == "measured" and rev["rt_hf"] == rev["rt_hf"]
                and rev["rt_lf"] == rev["rt_lf"] and rev["ambience_db"] > -14.0):
            ratio = rev["rt_hf"] / max(rev["rt_lf"], 0.01)
            # No space is named here: the verdict above already names one, and
            # two names in one section is how a plate caption ended up beside a
            # "classic church sound" sentence.
            if ratio < 0.82:
                line("The tail shortens as it rises: the highs fade before the lows.")
                line("That is a dark, damped tail, and it is what makes an Andean")
                line("ensemble breathe.")
            elif ratio > 1.15:
                line("The top rings longer than the bottom: the reverb keeps its high")
                line("band open instead of damping it.")
            else:
                line("Low and high decay together: an even, controlled tail.")
        if rev["env_kurtosis"] > 6.0:
            line(f"Tail density (kurtosis {f1(rev['env_kurtosis'], '', 1)}) is high, "
                 "so the repeats are discrete: slapback, spring or gated rather than "
                 "a smooth room.")
        else:
            line(f"Tail density is smooth (kurtosis "
                 f"{f1(rev['env_kurtosis'], '', 1)}): a diffuse, room-like tail.")
    else:
        line("No tail energy could be read at all: the mix is very dry, or the audio")
        line("is too short or too quiet to measure a space on its own.")

    # 5 -------------------------------------------------------------------
    head("5. DELAY / ECHO   (validated on known-answer material)")
    if dly["candidates"]:
        if len(dly["candidates"]) > 1:
            line("Two separate repeats, at different times and routing:")
        for c in dly["candidates"]:
            nv = note_value(c["ms"], dly["tempo"])
            extra = f" ({nv} at {f1(dly['tempo'], ' BPM', 1)})" if nv else ""
            where = {"left": " on the left", "right": " on the right"}.get(c.get("side"), "")
            strength_word = ("strong" if c["strength"] >= 0.12
                             else "moderate" if c["strength"] >= 0.09 else "weak")
            line(f"Echo at {f1(c['ms'], ' ms', 0)}{extra}{where}.")
            line(f"  Broadband match {f1(c['strength'], '', 2)} ({strength_word}): the copy")
            line("  appears in all three bands at one lag, which is what separates an")
            line("  echo from a note played again.")
            if c["kind"] == "ping-pong":
                line("  Routing: PING-PONG. Each side repeats the other side's signal,")
                line("  so the echoes walk across the image instead of sitting centre.")
            elif c["kind"] == "mono":
                line("  Routing: centred. Both channels carry the same repeat, so it")
                line("  thickens the source without moving it.")
            elif c.get("side") == "left":
                line("  Routing: LEFT side only. The right does not repeat at this time,")
                line("  so this tap widens the left rather than the centre.")
            elif c.get("side") == "right":
                line("  Routing: RIGHT side only. The left does not repeat at this time,")
                line("  so this tap widens the right rather than the centre.")
            else:
                line("  Routing: STEREO. Each side repeats itself at its own time, which")
                line("  reads as width rather than as a rhythmic effect.")
            if c["feedback"] == c["feedback"]:
                line(f"  Feedback about {f1(c['feedback'] * 100.0, ' %', 0)}: the repeat")
                line(f"  at {f1(c['ms'] * 2.0, ' ms', 0)} is that much weaker.")
            else:
                line("  One clear repeat with no measurable second copy: no feedback")
                line("  tail, just a single tap.")
            if c["ms"] < 170 and c["kind"] != "ping-pong" and c.get("side") not in ("left", "right"):
                line("  Short and single - a slapback for size rather than an effect.")
    else:
        line("No echo found: between 40 and 950 ms there is no delayed copy of the")
        line("mix that appears in all three bands at the same time.")
        if dly.get("period_ms"):
            line(f"The mix does repeat every {f1(dly['period_ms'], ' ms', 0)}, but only in")
            line("the low band - that is the bass or a strumming pattern, not a delay.")

    # 6 -------------------------------------------------------------------
    head("6. COMPRESSION AND DYNAMICS   (medium confidence)")
    bullet(f"Overall level spread {f1(dyn['range_db'], ' dB')} (P95-P5 of 50 ms "
           "levels).")
    bullet(f"Level-transfer slope {f1(dyn['transfer_slope'], '', 2)}, an apparent "
           f"ratio near {f1(dyn['comp_ratio'], ':1', 1)} on the loud parts.")
    br = dyn["band_ranges"]
    line(f"Dynamic room per register: low {f1(br['low'], ' dB')}, mid "
         f"{f1(br['mid'], ' dB')}, high {f1(br['high'], ' dB')}.")
    tights = sorted(br.items(), key=lambda kv: kv[1])
    line(f"The {tights[0][0]} register is the most controlled and the "
         f"{tights[-1][0]} the most")
    line("open - the usual fingerprint of bus compression on this kind of material.")
    if dyn["pump_r"] < -0.25:
        line(f"Low end and mids move against each other (r {f1(dyn['pump_r'], '', 2)} "
             f"at {dyn['pump_lag_ms']} ms):")
        line("  the bombo/kick ducks the mids - sidechained or low-triggered bus")
        line("  compression with a release in that range.")
    else:
        line("No pumping between low end and mids: the compression is not being")
        line("triggered by the bombo alone.")
    if harm["even_db"] == harm["even_db"]:
        line(f"Harmonic profile of the low-mid notes: even harmonics "
             f"{f1(harm['even_db'], ' dB', 0)}, odd {f1(harm['odd_db'], ' dB', 0)} "
             "below the fundamental.")
        if harm["odd_db"] > -14.0 and harm["even_db"] > -18.0:
            line("That is a harmonically rich, dense profile - tape/valve colour, an")
            line("exciter, or simply bright instruments close-mic'd. Weak evidence, so")
            line("treat the saturation note as a hint only.")

    # 7 -------------------------------------------------------------------
    head("7. STEREO IMAGE AND SPACIOUSNESS   (high confidence)")
    bullet(f"Side vs mid {f1(img['width_db'], ' dB')}; L/R correlation "
           f"{f1(img['corr'], '', 2)}.")
    bullet(f"Mono fold-down costs {f1(-img['mono_drop_db'], ' dB', 2)} - "
           + ("phase-compatible." if img["mono_drop_db"] > -1.5 else "watch the phase."))
    line(f"Sides by register: low {f1(spec['width_bass'], ' dB')}, mid "
         f"{f1(spec['width_overall'], ' dB')}, air {f1(spec['width_air'], ' dB')}.")
    if spec["width_air"] > spec["width_overall"] + 2.0:
        line("Air is wider than the middle: an exciter or M/S high shelf, or spaced")
        line("overheads - that is what reads as open, expensive space.")
    line(f"Pan lean (R minus L): low {f1(bal['low'], ' dB')}, mid "
         f"{f1(bal['mid'], ' dB')}, high {f1(bal['high'], ' dB')}.")
    if abs(bal["mid"]) > 1.5:
        side = "right" if bal["mid"] > 0 else "left"
        line(f"The midrange leans {side}: instruments were panned by ear rather than")
        line("left in the centre - typical for charango/guitar pairs.")

    # 8 -------------------------------------------------------------------
    head("8. TRICKS THE ENGINEER PROBABLY USED")
    tricks = []
    if rev["rt_mid"] == rev["rt_mid"] and rev["rt_mid"] > 1.4 and rev["tail_runs"] >= 6:
        tricks.append(f"A shared long reverb ({f1(rev['rt_mid'], ' s')}) with a "
                      f"{f1(rev['predelay_ms'], ' ms', 0)} pre-delay: one space holds "
                      "the ensemble together.")
    if rev["rt_mid"] == rev["rt_mid"] and rev["rt_mid"] < 0.9 and rev["tail_runs"] >= 6:
        tricks.append("Short, close reverbs: size comes from the arrangement and the "
                      "panning, not from a long tail.")
    if dly["candidates"] and dly["candidates"][0]["kind"] == "ping-pong":
        tricks.append("Ping-pong delay used as a width tool rather than an obvious "
                      "effect.")
    if spec["peaks"] and spec["peaks"][0][0] >= 2000 and spec["peaks"][0][1] > 2.5:
        tricks.append(f"A presence lift near {spec['peaks'][0][0]:g} Hz - the standard "
                      "way to push a quena or a voice to the front of a dense mix.")
    if spec["dips"] and spec["dips"][0][1] < -2.0:
        tricks.append(f"A cut near {spec['dips'][0][0]:g} Hz to make room for the lead.")
    if spec["width_bass"] < -12:
        tricks.append("Bass and bombo forced to mono so the bottom stays solid while "
                      "everything above stays wide.")
    if spec["width_air"] > spec["width_overall"] + 2.0:
        tricks.append("The top is wider than the middle - an M/S air shelf rather than "
                      "a plain high boost.")
    if loud["plr"] == loud["plr"] and loud["plr"] < 9.0:
        tricks.append("A limiter feeding the loudness: the last 3-4 dB of peak come from "
                      "the master chain, not the mix.")
    if dyn["pump_r"] < -0.25:
        tricks.append("The low end ducks the midrange slightly, which makes the groove "
                      "feel bigger than the meter says.")
    if not tricks:
        line("Nothing exotic stood out: a clean mix without obvious gimmicks.")
    else:
        for t in tricks:
            bullet(t)

    # 9 -------------------------------------------------------------------
    head("9. IF YOU WANT TO REBUILD THIS SOUND")
    if rev["rt_mid"] == rev["rt_mid"] and rev["tail_runs"] >= 6:
        wet = "20-30 %" if rev["rt_mid"] > 1.4 else "10-18 %"
        bullet(f"Reverb: {rev['type_hint']}, decay {decay_phrase(rev)}, "
               f"pre-delay {f1(rev['predelay_ms'], ' ms', 0)}, about {wet} on the "
               "ensemble bus.")
    if dly["candidates"]:
        c = dly["candidates"][0]
        bullet(f"Delay: {c['kind']} at {f1(c['ms'], ' ms', 0)}, feedback "
               f"{f1(c['feedback'] * 100.0, ' %', 0)}, low-cut the repeats near 300 Hz "
               "so they only add air.")
    if spec["hpf_hz"]:
        bullet(f"High-pass everything except bombo and bass near "
               f"{max(60.0, spec['hpf_hz']):g} Hz.")
    if spec["peaks"]:
        fc, d, _, _ = spec["peaks"][0]
        bullet(f"Lead EQ: +{min(6.0, d):.1f} dB near {fc:g} Hz with a wide Q, and a "
               "matching dip on the accompaniment.")
    if spec["dips"]:
        fc, d = spec["dips"][0]
        bullet(f"Carve {abs(d):.1f} dB out around {fc:g} Hz where the lead needs room.")
    bullet(f"Master: aim for about {f1(loud['lufs'], ' LUFS')} with a true peak near "
           f"{f1(loud['tp'], ' dBTP')}; that is the loudness/peak relationship you hear "
           "here.")

    # 10 ------------------------------------------------------------------
    head("10. THE ANDEAN READ")
    line("Context, not measurement: Andean ensembles are usually tracked as a room")
    line("with a few close mics, so one space appears on every instrument.")
    andean = []
    if rev["rt_mid"] == rev["rt_mid"] and rev["rt_mid"] >= 1.2 and rev["tail_runs"] >= 6:
        andean.append("The long shared tail fits a church or hall date, or a single "
                      "plate printed across the ensemble.")
    if spec["peaks"] and any(2000 <= p[0] <= 5000 for p in spec["peaks"]):
        andean.append("The presence lift sits where quena and sampona live: it makes "
                      "the panpipes cut without turning them harsh.")
    if spec["width_overall"] > -6.0:
        andean.append("A wide midrange fits charango and guitar spread left/right "
                      "around a centred lead.")
    if spec["width_bass"] < -12:
        andean.append("Mono low end keeps the bombo from smearing the bottom of the "
                      "ensemble.")
    if loud["lra"] == loud["lra"] and loud["lra"] < 6.0:
        andean.append("The tight loudness range says this was mastered for playback, "
                      "not for concert-hall dynamics.")
    if not andean:
        line("Nothing specifically Andean stood out beyond the instruments themselves.")
    else:
        for a in andean:
            bullet(a)
    line()
    line("Reverb, delay and compression readings are inferred from the finished")
    line("stereo mix and can be fooled by dense arrangements. Treat them as")
    line("directions to try, not as a session recall.")

    return wrap_lines(lines)


def verdict_tone(spec):
    tilt = spec["tilt_db_oct"]
    if tilt > -2.0:
        bright = "bright, forward balance"
    elif tilt > -4.0:
        bright = "fairly even, slightly bright balance"
    elif tilt > -6.0:
        bright = "warm, mid-forward balance"
    else:
        bright = "dark, low-heavy balance"
    if spec["peaks"]:
        fc, d, _, _ = spec["peaks"][0]
        return f"{bright}; the strongest single move is near {fc:g} Hz (+{d:.1f} dB)."
    return bright + "."


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.json:
        emit("stage", stage="reading audio")
    L, R, fs = read_audio(args.input)
    if len(L) < fs // 2:
        if args.json:
            emit("error", message="too little audio to analyse")
        return 2
    duration = len(L) / fs
    peak = max(float(np.max(np.abs(L))), float(np.max(np.abs(R))))
    if peak > 4.0:
        L = L / peak * 0.99
        R = R / peak * 0.99

    if args.json:
        progress(0.08, "measuring loudness")
    loud = measure_loudness(L, R, fs)
    if args.json:
        progress(0.24, "measuring dynamics")
    dyn = measure_dynamics(L, R, fs)
    if args.json:
        progress(0.40, "measuring tonal balance")
    spec = measure_spectrum(L, R, fs)
    if args.json:
        progress(0.54, "measuring stereo image")
    img = measure_image(L, R, fs)
    bal = measure_balance(L, R, fs)
    if args.json:
        progress(0.68, "measuring reverb decay")
    rev = measure_reverb(L, R, fs)
    rev.update(reverb_label(rev))
    if args.json:
        progress(0.84, "measuring delay patterns")
    dly = measure_delay(L, R, fs)
    harm = measure_harmonics(L, R, fs)
    clip = measure_clipping(L, R, fs)
    if args.json:
        progress(0.94, "writing the report")

    # The plug-in always captures to input.wav; show something a reader understands.
    display_name = os.path.basename(args.input)
    if display_name.lower () == "input.wav":
        display_name = "captured mix"

    report = build_report({"name": display_name, "duration": duration},
                          loud, dyn, spec, rev, dly, harm, clip, img, bal, fs)

    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n")

    metrics = {
        "duration_s": duration,
        "sample_rate": fs,
        "lufs": loud["lufs"],
        "lra": loud["lra"],
        "true_peak": loud["tp"],
        "crest": loud["crest"],
        "tilt_db_oct": spec["tilt_db_oct"],
        "width_db": img["width_db"],
        "corr": img["corr"],
        "rt_mid_s": rev["rt_mid"],
        "predelay_ms": rev["predelay_ms"],
        "delay_ms": dly["candidates"][0]["ms"] if dly["candidates"] else 0.0,
        "delay_kind": dly["candidates"][0]["kind"] if dly["candidates"] else "none",
        "delay_side": dly["candidates"][0].get("side", "both") if dly["candidates"] else "none",
        "delay_match": dly["candidates"][0]["strength"] if dly["candidates"] else 0.0,
        "delay_ms2": dly["candidates"][1]["ms"] if len (dly["candidates"]) > 1 else 0.0,
        "delay_kind2": dly["candidates"][1]["kind"] if len (dly["candidates"]) > 1 else "none",
        "delay_side2": dly["candidates"][1].get("side", "both") if len (dly["candidates"]) > 1 else "none",
        "tempo": dly["tempo"] or 0.0,
        "hpf_hz": spec["hpf_hz"] or 0.0,
        "bands_hz": BANDS,
        "bands_db": spec["eq_resid"],
        "bands_width_db": spec["width_db"],
        "rt_hz": OCTAVES,
        "rt_s": [rev["rt"][fc] if rev["rt"][fc] == rev["rt"][fc] else 0.0
                 for fc in OCTAVES],
        "ambience_db": rev["ambience_db"],
        "rt_lo_s": rev["rt_lo"],
        "rt_hi_s": rev["rt_hi"],
        "rt_confidence": rev["rt_conf"],
        "rt_source": rev["rt_source"],
        "exposed_tail_s": rev["exposed_s"],
        "longest_tail_s": rev["longest_s"],
        "reverb_label": rev["label"],
        "reverb_size": rev["size"] or "",
    }
    with open(os.path.join(args.output, "metrics.txt"), "w", encoding="utf-8") as fh:
        for k, v in metrics.items():
            if isinstance(v, list):
                fh.write(f"{k}=" + ",".join(f"{x:.4g}" for x in v) + "\n")
            elif isinstance(v, str):
                fh.write(f"{k}={v}\n")
            else:
                fh.write(f"{k}={v:.6g}\n")

    with open(os.path.join(args.output, "report.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "meta": {"name": display_name, "duration": duration},
            "loudness": loud, "dynamics": dyn,
            "spectrum": {k: v for k, v in spec.items()
                         if k not in ("band_db", "width_db", "eq_resid")},
            "eq_resid": spec["eq_resid"], "bands": BANDS, "width": spec["width_db"],
            "reverb": rev, "delay": dly, "harmonics": harm, "clipping": clip,
            "image": img, "balance": bal,
        }, fh, indent=1, default=lambda o: None)

    if args.json:
        emit("done", dir=os.path.abspath(args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())

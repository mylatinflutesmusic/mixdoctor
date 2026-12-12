#!/usr/bin/env python3
"""Known-answer check for the Mix Doctor reverb read.

    python tests/check_reverb_decay.py

Each fixture has a decay time we know by construction.  The script runs the real
engine (engine/mix_report.py) on it and checks rt_mid_s, rt_confidence and
rt_source in metrics.txt, plus that report.txt no longer says the decay cannot
be timed.  It exists so a later change to measure_reverb() cannot quietly bring
back "cannot be timed".

Windows are the value measured on 2026-12-12 on this machine, plus or minus
0.25 s.  The headline is the slowest of the timed descents (the 92nd percentile),
because every timed descent is a floor, so it can pass the true decay by a
little.  The engine and the made-up fixtures are deterministic, so a repeat run
gives the same numbers; a change of method moves them and fails the check.  Note
that a 2.0 s and a 3.5 s hall read almost the same here: in dense music the
longest tail cannot be followed, so the headline saturates near 2 s and the
size class saturates with it.  The check guards that, not the exact truth.

    fixture               true decay   rt_mid_s window   size class    confidence
    hall.wav                 2.5 s      1.30 - 1.85 s     plate         low, medium
    dry.wav                  none       0.30 - 0.65 s     none          any
    echo.wav                 none       1.75 - 2.35 s     none (dry)    low, medium
    song + 2.0 s hall        2.0 s      1.80 - 2.35 s     a hall        low, medium
    song + 3.5 s hall        3.5 s      1.85 - 2.45 s     a hall        low, medium

All five cases still have to come back as `measured` with an exposed tail, and
the verdict has to name the size class of the headline decay.  Those two checks
are what stop "cannot be timed" and a caption that disagrees with its number
from coming back.

The two song fixtures are made here from the real track plus a synthetic hall
(exponentially decaying noise, 40 % and 25 % wet).  If the song is not in the
repository root those two cases are reported as skipped, not as passed.

To prove the check itself still bites, run it against a deliberately broken copy
of the engine; it must exit non-zero:

    set MIXDOC_ENGINE=some_broken_engine.py
    python tests/check_reverb_decay.py
"""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal as sps

# MIXDOC_ENGINE points the check at another copy of the engine, which is how the
# script is used to prove the check itself: a deliberately broken engine must
# fail it.  It is the same variable the plug-in uses to find its engine.
ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("MIXDOC_ENGINE", ROOT / "engine" / "mix_report.py"))
SYNTH = ROOT / "tests" / "synth"

CASES = [
    ("hall.wav (2.5 s hall, 35 % wet)", SYNTH / "hall.wav",
     dict(lo=1.30, hi=1.85, conf=("low", "medium"), source="measured")),
    ("dry.wav (notes only)", SYNTH / "dry.wav",
     dict(lo=0.30, hi=0.65, conf=("high", "medium", "low"), source="measured")),
    ("echo.wav (375 ms echo, no reverb)", SYNTH / "echo.wav",
     dict(lo=1.75, hi=2.35, conf=("low", "medium"), source="measured")),
    ("song + 2.0 s hall (40 % wet)", None,
     dict(lo=1.80, hi=2.35, conf=("low", "medium"), source="measured",
          rt60=2.0, wet=40.0)),
    ("song + 3.5 s hall (25 % wet)", None,
     dict(lo=1.85, hi=2.45, conf=("low", "medium"), source="measured",
          rt60=3.5, wet=25.0)),
]


# A number in brackets, should a caption ever carry a range again: it must
# contain the decay printed with it.
BAND_RANGE = re.compile(r"\((\d+(?:\.\d+)?)-(\d+(?:\.\d+)?) s\)")


def load_engine():
    spec = importlib.util.spec_from_file_location("mdr_engine", ENGINE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ENGINE = load_engine()


def find_song():
    """The real track, found by name so the odd character in it is not typed."""
    for name in sorted(os.listdir(ROOT)):
        low = name.lower()
        if low.startswith("02") and low.endswith(".wav"):
            return ROOT / name
    return None


def make_ir(fs, rt60, seed):
    r = np.random.default_rng(seed)
    n = int(rt60 * fs)
    t = np.arange(n) / fs
    h = r.normal(0, 1, n) * np.exp(-6.9078 * t / rt60)
    h[: int(0.008 * fs)] = 0.0                      # a little pre-delay
    return h / np.sqrt(np.sum(h * h))


def wet_copy(song, out, rt60, wet_pct, seconds=40.0, seed=7):
    """The song with a known hall added, so the answer is known by construction."""
    data, fs = sf.read(song, always_2d=True, dtype="float64")
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    start = int(0.5 * fs)
    n = int(min(seconds, len(data) / fs - 1) * fs)
    L, R = data[start:start + n, 0].copy(), data[start:start + n, 1].copy()
    wl = sps.fftconvolve(L, make_ir(fs, rt60, seed))[:n]
    wr = sps.fftconvolve(R, make_ir(fs, rt60, seed + 1))[:n]
    wl *= np.sqrt(np.mean(L * L)) / max(np.sqrt(np.mean(wl * wl)), 1e-12)
    wr *= np.sqrt(np.mean(R * R)) / max(np.sqrt(np.mean(wr * wr)), 1e-12)
    w = wet_pct / 100.0
    yl, yr = (1 - w) * L + w * wl, (1 - w) * R + w * wr
    g = max(np.abs(yl).max(), np.abs(yr).max())
    sf.write(out, np.stack([yl / g * 0.85, yr / g * 0.85], 1), fs)
    return out


def analyse(wav, out_dir):
    cmd = [sys.executable, str(ENGINE), "--input", str(wav), "--output", str(out_dir)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError("engine exited {}: {}".format(res.returncode, res.stderr.strip()))
    metrics = {}
    for line in (out_dir / "metrics.txt").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            metrics[key.strip()] = value.strip()
    text = (out_dir / "report.txt").read_text(encoding="utf-8")
    return metrics, text


def as_float(metrics, key):
    try:
        return float(metrics.get(key, "nan"))
    except ValueError:
        return float("nan")


def check(name, wav, want, work):
    problems = []
    metrics, text = analyse(wav, work / "out")
    rt = as_float(metrics, "rt_mid_s")
    conf = metrics.get("rt_confidence", "")
    source = metrics.get("rt_source", "")
    exposed = as_float(metrics, "exposed_tail_s")

    if not (rt == rt):
        problems.append("rt_mid_s missing or not a number")
    elif not (want["lo"] <= rt <= want["hi"]):
        problems.append("rt_mid_s {:.2f} outside {:.1f}-{:.1f}".format(
            rt, want["lo"], want["hi"]))
    if conf not in want["conf"]:
        problems.append("rt_confidence '{}' not in {}".format(conf, "/".join(want["conf"])))
    if source != want["source"]:
        problems.append("rt_source '{}' is not '{}'".format(source, want["source"]))
    if exposed != exposed or exposed <= 0.0:
        problems.append("no exposed tail was timed (exposed_tail_s={})".format(exposed))
    if "cannot be timed" in text.lower():
        problems.append("report.txt still says the decay cannot be timed")

    # The verdict has to name the size class that holds the headline decay, so
    # a caption cannot describe the tail as something smaller or larger than the
    # number printed above it.
    section = text.split("## 4.")[1].split("## 5.")[0] if "## 4." in text else ""
    ambience = as_float(metrics, "ambience_db")
    band = "-"
    if (rt == rt and source == "measured" and rt > 0.0
            and ambience == ambience and ambience > -11.0):
        band = _ENGINE.size_name(rt)
        verdict = section.split("Verdict:")[-1] if "Verdict:" in section else ""
        if band not in verdict:
            problems.append("verdict does not name '{}' for a {:.2f} s decay"
                            .format(band, rt))

    # Should a caption ever carry a range again, it has to hold the decay.
    for closed in BAND_RANGE.finditer(text):
        lo_b, hi_b = float(closed.group(1)), float(closed.group(2))
        if rt == rt and not (lo_b <= rt <= hi_b):
            problems.append("size caption '{}-{} s' does not contain the decay "
                            "{:.2f} s".format(closed.group(1), closed.group(2), rt))

    return dict(name=name, rt=rt, conf=conf, source=source, exposed=exposed, band=band,
                window="{:.1f}-{:.1f}".format(want["lo"], want["hi"]),
                problems=problems)


def main():
    if not ENGINE.exists():
        print("engine not found: {}".format(ENGINE))
        return 2
    for path in [SYNTH / "hall.wav", SYNTH / "dry.wav", SYNTH / "echo.wav"]:
        if not path.exists():
            print("fixture missing: {}".format(path))
            print("regenerate it with tests/_gen_delay_cases.py and tests/andean_synth.py")
            return 2

    work = Path(tempfile.mkdtemp(prefix="mixdoc-reverb-"))
    rows, failures, skipped = [], [], []
    try:
        song = find_song()
        for index, (name, wav, want) in enumerate(CASES):
            if wav is None:
                if song is None:
                    skipped.append(name)
                    continue
                wav = wet_copy(song, work / "wet_{}.wav".format(index),
                               want["rt60"], want["wet"])
            row = check(name, wav, want, work / "case{}".format(index))
            rows.append(row)
            failures += ["{}: {}".format(name, p) for p in row["problems"]]
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print("{:32s} {:>8s} {:>8s} {:>9s} {:>11s} {:>13s}  {}".format(
        "fixture", "rt_mid_s", "conf", "source", "window", "size caption", "result"))
    for r in rows:
        print("{:32s} {:>8.2f} {:>8s} {:>9s} {:>11s} {:>13s}  {}".format(
            r["name"], r["rt"], r["conf"], r["source"], r["window"], r["band"],
            "ok" if not r["problems"] else "FAIL"))
    for name in skipped:
        print("{:32s} {:>8s} {:>8s} {:>9s} {:>11s} {:>13s}  {}".format(
            name, "-", "-", "-", "-", "-", "skipped (song not found)"))

    if failures:
        print("\n{} check(s) failed:".format(len(failures)))
        for line in failures:
            print("  " + line)
        return 1
    print("\nall {} fixtures inside their windows".format(len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

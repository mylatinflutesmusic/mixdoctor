"""Andean Stem Splitter - separation engine.

Launched by the VST3 plug-in as a subprocess:

    python andean_split.py --input song.wav --output stems/ --json

Every stdout line is a JSON object so the plug-in can follow the run:

    {"event": "stage",    "stage": "loading model"}
    {"event": "progress", "pct": 0.42, "stage": "separating"}
    {"event": "done",     "dir": "...", "stems": [{"name": "quena", "path": "..."}]}
    {"event": "error",    "message": "..."}

Stage 1 is HTDemucs (6 sources: vocals, drums, bass, other, guitar, piano).
Stage 2 is the Andean router in router.py, which turns the tonal pool into
quena / sampona / charango / guitar / violin and the drum stem into bombo /
percussion.  Works offline on CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

MODEL_SR = 44100
STEM_ORDER = ["quena", "sampona", "charango", "guitar", "violin",
              "bombo", "bass", "vocals", "percussion", "other"]


def emit(**obj) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


class Progress:
    def __init__(self, lo: float, hi: float, stage: str):
        self.lo, self.hi, self.stage = lo, hi, stage
        self.last = -1.0

    def __call__(self, pct: float, stage: str | None = None) -> None:
        value = self.lo + (self.hi - self.lo) * max(0.0, min(1.0, pct))
        if value - self.last < 0.01 and value < 0.999:
            return
        self.last = value
        emit(event="progress", pct=round(value, 4), stage=stage or self.stage)


def load_audio(path: str):
    import soundfile as sf
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return data.T.copy(), int(sr)          # (channels, samples)


def save_audio(path: str, data: np.ndarray, sr: int) -> None:
    import soundfile as sf
    if data.ndim == 1:
        data = data[None, :]
    sf.write(path, np.ascontiguousarray(data.T), sr, subtype="FLOAT")


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(sr_in, sr_out)
    up, down = sr_out // g, sr_in // g
    return resample_poly(x, up, down, axis=-1).astype(np.float32)


def neural_stems(mix: np.ndarray, model_name: str, device: str,
                 progress: Progress | None) -> dict[str, np.ndarray]:
    """Run HTDemucs chunk-wise so progress can be reported and memory stays low."""
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "PyTorch/Demucs are not installed. Run:\n"
            "  python -m pip install torch torchaudio --index-url "
            "https://download.pytorch.org/whl/cpu\n"
            "  python -m pip install demucs soundfile\n"
            f"(import error: {exc})") from exc

    if progress:
        progress(0.02, "loading model")
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    model = get_model(model_name)
    model.eval()
    names = list(model.sources)
    if progress:
        progress(0.06, "separating (neural stage)")

    # Global level reference keeps chunk-to-chunk levels identical.
    ref = mix.mean(axis=0)
    ref_mean = float(ref.mean())
    ref_std = float(ref.std()) or 1.0
    norm = (mix - ref_mean) / ref_std
    n_ch = norm.shape[0]
    if n_ch == 1:
        norm = np.vstack([norm, norm])
    if n_ch > 2:
        norm = norm[:2]

    total = norm.shape[1]
    seg = MODEL_SR * 25
    overlap = MODEL_SR * 1
    step = seg - overlap
    starts = list(range(0, max(total - overlap, 1), step)) or [0]

    out = {name: np.zeros((2, total), dtype=np.float32) for name in names}
    weight = np.zeros(total, dtype=np.float32)

    for i, start in enumerate(starts):
        end = min(start + seg, total)
        chunk = norm[:, start:end]
        if chunk.shape[1] < MODEL_SR // 2:      # too short for the model
            chunk = np.pad(chunk, ((0, 0), (0, MODEL_SR // 2 - chunk.shape[1])))
        t = torch.from_numpy(np.ascontiguousarray(chunk))
        with torch.no_grad():
            est = apply_model(model, t[None], device=device, shifts=1,
                              split=True, overlap=0.25, progress=False)[0]
        # to numpy before any arithmetic: mixing torch tensors with numpy 2.x
        # arrays trips __array_wrap__ compatibility paths.
        est = est.cpu ().numpy ().astype (np.float32, copy=False) * ref_std + ref_mean
        length = end - start
        est = est[:, :length]
        # Equal-power cross-fade over the overlap region.
        ramp = np.ones(length, dtype=np.float32)
        fade = min(overlap, length // 2)
        if fade > 8:
            if start > 0:
                ramp[:fade] = np.linspace(0.0, 1.0, fade) ** 0.5
            if end < total:
                ramp[-fade:] *= np.linspace(1.0, 0.0, fade) ** 0.5
        for j, name in enumerate(names):
            out[name][:, start:end] += est[j, :length] * ramp
        weight[start:end] += ramp
        if progress:
            progress(0.06 + 0.84 * (i + 1) / len(starts), "separating (neural stage)")

    weight = np.maximum(weight, 1e-6)
    for name in names:
        out[name] /= weight
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Andean stem separation engine")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="htdemucs_6s")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--targets", default=",".join(STEM_ORDER))
    ap.add_argument("--keep-neural", action="store_true")
    ap.add_argument("--router", choices=("auto", "heuristic"), default="auto",
                    help="auto = hand-written router blended with the learned "
                         "mask model; heuristic = the hand-written router only")
    ap.add_argument("--ai-weight", type=float, default=None,
                    help="share of the learned mask (0..1); default is the "
                         "calibrated router.AI_WEIGHT")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    started = time.time()
    try:
        if not os.path.isfile(args.input):
            raise RuntimeError(f"input file not found: {args.input}")
        os.makedirs(args.output, exist_ok=True)

        targets = [s.strip() for s in args.targets.split(",") if s.strip()]
        emit(event="stage", stage="reading audio")
        mix, sr = load_audio(args.input)
        duration = mix.shape[1] / float(sr)
        emit(event="stage", stage=f"audio {duration:.1f}s @ {sr} Hz")

        mix_model = resample(mix, sr, MODEL_SR)
        stems = neural_stems(mix_model, args.model, args.device,
                             Progress(0.0, 0.90, "separating"))

        # Back to the session sample rate so stems line up with the timeline.
        for name in list(stems):
            stems[name] = resample(stems[name], MODEL_SR, sr)

        import router

        ai_bundle = None
        ai_weight = 0.0 if args.router == "heuristic" else args.ai_weight
        if args.router != "heuristic":
            try:
                import ai_router
                ai_bundle = ai_router.load_model()
            except Exception:
                ai_bundle = None
        stage = ("andean routing (learned router)" if ai_bundle is not None
                 else "andean routing")
        emit(event="stage", stage=stage)

        pool = np.zeros_like(stems.get("other", mix))
        for name in ("other", "guitar", "piano"):
            if name in stems:
                pool += stems[name]

        written: list[dict] = []
        paths = {name: os.path.join(args.output, f"{name}.wav")
                 for name in router.TONAL_STEMS}
        paths["_residual"] = os.path.join(args.output, "other.wav")
        router.route_tonal_pool(
            pool, sr, paths, ai_weight=ai_weight, ai_bundle=ai_bundle,
            progress=lambda p, s=None: emit(event="progress",
                                            pct=round(0.90 + 0.05 * p, 4),
                                            stage=stage))

        router.split_bombo(
            stems.get("drums", np.zeros_like(mix)), sr,
            os.path.join(args.output, "bombo.wav"),
            os.path.join(args.output, "percussion.wav"))

        for name in ("bass", "vocals"):
            if name in stems:
                save_audio(os.path.join(args.output, f"{name}.wav"),
                           stems[name], sr)

        if args.keep_neural:
            raw = os.path.join(args.output, "_neural")
            os.makedirs(raw, exist_ok=True)
            for name, data in stems.items():
                save_audio(os.path.join(raw, f"{name}.wav"), data, sr)

        for name in STEM_ORDER:
            path = os.path.join(args.output, f"{name}.wav")
            if os.path.isfile(path) and (name in targets or not targets):
                written.append({"name": name, "path": path})

        emit(event="done", dir=os.path.abspath(args.output),
             elapsed=round(time.time() - started, 2), stems=written)
        return 0
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        emit(event="error", message=str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

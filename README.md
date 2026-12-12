# Andean Mix Doctor

A VST3 plug-in that listens to a finished Andean mix and reports how it was
mixed and mastered: loudness, dynamics, stereo width, tonal balance, reverb
decay, saturation and a plain-English rebuild recipe.

Insert it on the master, press **Capture**, play the song once, then press
**Analyse**. The plug-in writes a report folder with `report.txt` (the words),
`report.json` (the numbers) and `metrics.txt` (a key=value table for other
tools).

The measuring is done by a Python script that ships inside the plug-in bundle
(`Contents/Resources/engine/mix_report.py`). The plug-in starts it, reads its
progress lines and shows the result.

**Full documentation: [MIXDOCTOR.md](MIXDOCTOR.md)**

---

## Platforms

| Platform | State |
| --- | --- |
| Windows 10/11, x86_64 | Built and tested. |
| macOS 10.13 High Sierra, Intel | Built by GitHub Actions (`.github/workflows/macos.yml`). Needs a test on a real 10.13 Mac. |

The macOS build targets `x86_64` with `CMAKE_OSX_DEPLOYMENT_TARGET=10.13` and
does not use `<filesystem>`, because the C++ library on High Sierra has none.
It does not run on Apple Silicon Macs, and it is not a universal binary.

## Requirements

The plug-in needs Python 3 with `numpy`, `scipy` and `soundfile`.

- Windows: install Python 3.10 or newer, then `pip install numpy scipy soundfile`.
- macOS 10.13: install Python 3.11 (python.org builds support High Sierra), then
  the same `pip install`. A newer Python or newer `numpy`/`scipy` wheels may
  refuse to install on 10.13.

The plug-in looks for `python` (Windows) or `python3` (macOS) on the PATH. Set
the environment variable `MIXDOC_PYTHON` to a full path to choose a different
interpreter.

## Build from source

The build needs CMake 3.25 or newer, a C++17 compiler, and the VST3 SDK at
`third_party/vst3sdk` (the workflow fetches it at a pinned commit).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

The result is `build/VST3/Release/Andean Mix Doctor.vst3`. On macOS, copy it to
`~/Library/Audio/Plug-Ins/VST3/`.

## Tests

`tests/check_reverb_decay.py` runs the engine on signals with a known decay and
fails when the reported number, the confidence or the size name drifts.

```sh
pip install numpy scipy soundfile
python tests/check_reverb_decay.py
```

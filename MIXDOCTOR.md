# Andean Mix Doctor

A second, separate VST3 in this repository. It does not split anything: it
reads a finished stereo mix and reports how the record was put together - how
loud and limited the master is, which EQ moves are audible, how much reverb
there is and what kind, which delays are in play and how they are routed, how
the compression behaves, how wide the image is, and the production tricks that
left fingerprints.

Same host workflow as the splitter: insert on the master, press **Capture**,
play the song through once, press **Analyse mix**.

Capture follows the transport: audio is recorded only while the host is
playing, and the take ends by itself when playback stops. The panel then shows
**CAPTURED** with the length of the take, and that is exactly the length the
analysis measures - the run below read "captured 26.4 s" and the report header
said "26.4 s". Earlier builds kept recording while the transport was stopped,
so the analysed length could be seconds longer than the number on screen.
Stopping playback in the middle of a song therefore ends the take; press
**Capture** again to record further.

## What it measures

| Section | Method |
| --- | --- |
| Loudness / master bus | ITU-R BS.1770 K-weighted integrated LUFS with gating, short-term loudness range, 4x oversampled true peak, RMS, crest factor, peak-to-loudness, flat-top detection above -6 dBFS |
| EQ curve | Long-term Welch spectrum in 1/3-octave bands 25 Hz - 16 kHz, least-squares tilt fit, residual shelves/bells/dips, high-pass corner, mono-bass check |
| Reverb | Post-attack energy (direct-to-tail, 200-600 ms) per band as the primary measure of wetness; T60 timed from steady descents that sit below the local peak in each octave band, weighted by how long each descent ran, and printed with a confidence that says how much of the decay was actually followed; a labelled low-confidence range from the tail level when no descent can be followed; pre-delay by back-extrapolating the decay line to the direct level; tail kurtosis for diffuse vs discrete |
| Delay / echo | Normalised waveform cross-correlation at lags 40-950 ms in three bands; a repeat only counts when the copy appears in **all three bands**, which is what separates an echo from a note played again. Routing from regressing each channel on its own and the other channel's delayed signal (own + other weights), with identical channels read as centred |
| Dynamics | 50 ms level spread, level-transfer slope to estimate bus compression ratio, per-register dynamic range, low-end-vs-mid correlation for pumping/ducking, harmonic profile for saturation evidence |
| Stereo | Mid/side energy overall and per band, L/R correlation, mono fold-down loss, pan lean per register |
| The Andean read | Maps the findings onto Andean practice (panpipe presence, charango/guitar width, mono bombo, church/hall dates) explicitly labelled as context, not measurement |

The report ends with a short "if you want to rebuild this sound" list of
concrete starting settings, and states that reverb, delay and compressor
readings are inferences from a stereo mix.

## Build

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1
```

The bundle lands in `build\VST3\Release\Andean Mix Doctor.vst3` next to the
splitter, with `engine\` copied into `Contents\Resources\engine`.

Only this plug-in can be built on its own:

```
cmake --build build --config Release --target AndeanMixDoctor
```

The Steinberg validator runs as part of the build (51 tests, 0 failures).

## Engine

`engine/mix_report.py` - numpy + scipy, no models, no network, no GPU. It reads
the captured WAV, measures, and writes `report.txt`, `metrics.txt` and
`report.json` into the report folder.

Discovery order for the script: `MIXDOC_ENGINE`, then
`<bundle>\Contents\Resources\engine\mix_report.py`, then
`%USERPROFILE%\Documents\AndeanMixDoctor\engine\mix_report.py`.
Python is `MIXDOC_PYTHON` if set, otherwise `python` from `PATH` (needs numpy and
scipy).

`tests/check_reverb_decay.py` runs the engine on known-answer material (a 2.5 s
hall, a dry mix, an echo, and the real track with 2.0 s and 3.5 s halls added)
and fails if the decay estimate, its confidence or its source moves out of the
window in its docstring:

```powershell
python tests\check_reverb_decay.py    # about 20 s, exit 0 = all fixtures inside their windows
```

Captured audio and reports live in `%USERPROFILE%\Documents\AndeanMixDoctor\reports\<timestamp>\`.
The report folder is saved with the project, so reopening a session shows the
last report without re-analysing anything.

## Verification state

Measured on this machine, Windows 11, REAPER 7.85:

* Built and validated: "Executed 51 Tests, 0 failed test(s)".
* In REAPER: inserted on the master of `tests/andean_full.rpp`, captured 24.7 s
  of the song, analysed it and read the report in the panel (EQ curve, width
  bars, scrolling text, all sections).
* Saved the project, quit, reopened: the panel came back at **REPORT READY**
  with the same report restored from disk.
* Capture/transport fix checked in the host: pressed Capture, played 26.4 s,
  stopped the transport, waited 5 s. The panel went from CAPTURING to
  **CAPTURED 26.4 s** on its own, and Analyse produced a report whose header
  reads "26.4 s", so the shown length and the measured length agree.
* Engine timing: about 35 s for a 4:06 song, about 7 s for 30 s of audio. The
  new reverb pass costs about 0.3 s per 30 s of audio on top of that (0.70 s to
  0.93 s for the 28 s capture, measured).
* Reverb calibration against synthetic material with known answers
  (`tests/synth`, 30 s): a dry percussive mix reads -12.6 dB post-attack energy
  and "moderate ambience"; the same mix with a 2.5 s hall at 35 % wet reads
  -6.2 dB and "very wet". The dry mix's own 500 ms bass pulse is reported as
  "no echo found", with a note that the mix repeats every 500 ms in the low
  band only, i.e. the material and not a delay.
* On the real track (`02 Sueños.wav`) the report reads -20.3 LUFS, -4.1 dBTP,
  crest 18.8 dB, "clear ambience", **no echo found**, mono low end and a
  presence lift - consistent with an open, dynamic concert recording rather
  than a crushed master.
* Echo detection validated on synthetic material with known answers, all four
  cases correct:

  | File | Printed | Reported |
  |---|---|---|
  | `hall.wav` | 375 ms ping-pong, 2.5 s hall | 375 ms, ping-pong, match 0.11 |
  | `echo.wav` | 375 ms, both channels | 375 ms, centred, match 0.18 |
  | `slap.wav` | 90 ms mono slapback | 90 ms, centred, match 0.25 |
  | `stereo.wav` | 250 ms left, 400 ms right | 400 ms right and 250 ms left, both listed, matches 0.16 / 0.09 |
  | `dry.wav` | no delay | no echo found |

  The generator is `tests/_gen_delay_cases.py`; each case takes about 8 s to
  analyse.

### Not verified, and known weak spots

* **Delay detection now reports a time or says "no echo found"; it no longer
  invents one.** The earlier failures came from ranking by a single broadband
  correlation, which let a bass note's own repeat (194 ms on the hall test,
  178 ms on the echo test) outrank the real 375 ms copy. Requiring the copy in
  all three bands fixed that. Remaining limits:
  * Delays under 150 ms need a clear copy (match 0.20) because a note's own
    decay correlates with itself there; a very soft short slap can be missed.
  * Up to two repeats are listed when they differ in time and side, which is
    what a two-tap stereo delay looks like. A third tap, or two taps on the
    same side, still collapse into the strongest one.
  * Repeats longer than 950 ms are out of range, and a delay printed through a
    heavy reverb tail can score low enough to be called absent.
  * The routing weights are evidence, not a recall of the plug-in's setting:
    "ping-pong", "centred" and "stereo" name what the repeat does, not what the
    engineer inserted.
* **Reverb time now always prints a number, with a confidence.** The headline
  is the length-weighted 92nd percentile of the timed descents, i.e. the
  slowest of them, because every timed descent is a floor: a tail that runs on
  under the next note is never followed to the end. Taking the middle of a set
  of floors understated long tails twice: a 3.5 s hall read 1.7 s and was named
  a plate. The printed range is the 30th-92nd percentile of the same descents.
  The confidence is set by how much of the decay was followed
  (`longest_tail_s / rt_mid`: high at 80% or more, medium from 35%, low below
  that, and never high with fewer than six descents). The word "at least" goes
  in front of the number whenever the confidence is low.
* One space name per section, and no second range. The size caption names only
  the class ("at least a hall"), the measured spread is printed once, and the
  dark/bright sentence names no space of its own, so a plate caption can no
  longer sit beside "a classic church sound" or beside a range it does not match.
* The headline saturates. A 2.0 s and a 3.5 s hall both read about 2.1 s in
  dense music, so the largest tail that can be named is a hall; a cathedral
  only appears when a long ring-out is actually captured.
* The earlier build had a gate that compared every frame with the median level
  of the whole song. A tail is always below that median, so the gate rejected
  the very stretches it was looking for; that is why older reports said the
  decay could not be timed. The gate is now the local peak over the previous
  1.5 s.
* Closed-loop checks on known material (30 s synthetics, and the real song with
  a synthetic hall added): `hall.wav`, a 2.5 s hall at 35% wet, reads **1.6 s**
  (low confidence, named a plate); the song with a 2.0 s hall at 40% reads
  **2.1 s**; with a 3.5 s hall at 25% it reads **2.1 s** (both named a hall);
  the dry synthetic, which holds only the notes' own decay, reads **0.4 s** at
  medium confidence and the report calls the mix fairly dry. A dry mix with a
  375 ms echo reads 2.0 s and is called fairly dry with the note-release note,
  which is the honest reading of an echo that repeats a note's decay.
* **The old fallback range is gone, because it was wrong.** With descent timing
  switched off, the tail level gave "very wet 2.5-4.5 s" to halls of 1.0, 1.5,
  2.0, 3.5 and 4.0 s alike, and "moderate 1.2-2.4 s" to a dry mix that holds no
  reverb at all. The tail level measures how wet a mix is, not how long it
  rings, so it cannot stand in for a decay time. When no descent can be
  followed the report now says the decay is not timed, leaves the ambience as
  the measured part, and records `rt_source=unknown`, `rt_mid_s=nan`.
* A capture under 4 s, or audio with no attacks at all (a drone), gets no
  number: `rt_source=unknown`, `rt_mid_s=nan`, and the report says the audio is
  too short or too quiet. It never guesses a range from a clip that cannot hold
  a tail.
* `exposed_tail_s`, `longest_tail_s` and `tail_runs` count only the bands the
  estimate is built from: the three mid octaves, unless the tail shows only in
  the low bands.
* A decay of 2 s or more is rarely followed past a third of its length in dense
  music, so the confidence on those readings stays low however tidy the fits
  look. The ambience figure is still the number to trust for wetness.
* The EQ read was validated on synthetic noise: a known -6 dB bell at 500 Hz
  came back as "-4.9 dB dip around 500 Hz" and a known +5 dB bell at 3 kHz as
  "+4.0 dB bell around 3150 Hz". A first test signal with a low-passed bed hid
  its own dip, so the dip check was repeated on flat noise.
* No listening test was made of the report's suggestions.
* The stereo/pan readings assume the mix is the full record; a partial capture
  (a verse, say) shifts the loudness and range figures.

## Layout

```
source/mixdoctor.*          VST3 component: capture, engine trigger, report state
source/mix_session.*        capture buffer, stage/progress, report hand-off
source/mix_engine.*         child-process launcher + JSON-lines protocol
source/mix_report.*         report model, report.txt/metrics.txt loader
source/mixdoctor_editor.*   VSTGUI panel: status, EQ + width graphs, report text
engine/mix_report.py        the analysis engine
```

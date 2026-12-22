# Phase 17 | Automatic analysis

The Analyze page starts in Automatic selection. Record or upload speech and choose Start analysis. The results page displays the selected method. Check this choice if the audio source is known. Manual Standard, Speaker playback and Phase 15 modes remain available. Calls and playback are estimated recording conditions. No detection method can determine the name of the app or the physical device from this score.

For compatibility, older API clients retain their existing mode. Use POST /api/audio/upload?auto_analyze=true&automatic=true to enable selection. The automatic flag is exclusive with phase15 and phase16. The app persists the selection request with the recording. Reanalysis uses the original route policy and verifies the selected detector, recorded window scores, bandwidth measurements and source replay. No old investigations were rewritten.

## Decision process

1. Existing audio validation and speech quality checks run first. An upload with insufficient speech can stop without a prediction.
2. The selector estimates power above 4 kHz and between 3 and 4 kHz. The existing telephone specialist takes priority for 12–65 seconds with less than 0.01% of power above 4 kHz and over 30 times as much power in the adjacent lower band. Narrowband audio outside this rule and clips under three seconds fall back to Standard.
3. For other speech the selector averages a learned playback score over speech windows of up to three seconds. A mean of 0.74 or higher selects Phase 16. Otherwise Standard uses the existing full-recording or Phase 14 fusion.
4. E12 stores the measurement, threshold, selection reason, model fingerprint and per-window scores. The playback score addresses recording conditions only. Each automatic estimate requires source reanalysis and recommends review. The PDF and UI distinguish the channel estimate from the final synthetic score.

## Training and scope

The initial whole-recording model used 1,425 direct and 1,650 playback examples. It correctly routed 192 of 192 direct and 244 of 284 physical development clips. Its scores varied with recording length, so we also evaluated a window-based alternative. The deployed model uses 3,551 direct, 1,732 simulated playback and 3,003 real playback windows from 400 direct, 200 simulated and 850 physical recordings. Related windows remain in the same split. The classes for the environment XGBoost detector are direct and playback. Human and synthetic speech appear in both classes. User recordings, filenames, labels of voice authenticity and device identifiers are excluded from its inputs.

We chose the playback cutoff on the development split by maximizing balanced routing accuracy. The selected model matched 191 of 192 direct and 283 of 284 physical development examples. The initial results and personal cases informed engineering choices. These tests are project evaluations and do not constitute a blind external validation.

Audio sources and preparation are documented in [Phase 15](phase15.md) and [Phase 16](phase16.md). Different source corpora can create shortcuts unrelated to the channel. Training did not include a dedicated corpus of live human microphone conversations recorded on the same devices. Music and newly encountered phones can lead to a wrong route. The bandwidth rule also cannot reliably identify every compressed or wideband call.

## Reproduction

Use the existing Phase 13–16 caches, acoustic models, speech data and Python environment. The initial experiment generates the test bandwidth cache. The second trains the deployed window model. Refit in an experiment copy if you need to preserve the current weights.

~~~powershell
.\.venv\Scripts\python -m training.phase17_fit
.\.venv\Scripts\python -m training.phase17_windows
.\.venv\Scripts\python -m training.phase17_eval
.\.venv\Scripts\python -m pytest -q
npm.cmd --prefix frontend run build
~~~

The optional local script training/phase17_cases.py uses previously supplied case IDs and local files solely for regression testing. It runs with neutral filenames, writes PDFs under output/Phase17/windows and leaves history unchanged. The root output/Phase17 PDFs are from the superseded whole-recording experiment.

## Results

| Test source | Expected method selected | Human correctly labeled | Synthetic correctly labeled | Automatic correct | Manual correct |
|---|---:|---:|---:|---:|---:|
| Direct samples | 45/50 | 15/22 | 24/28 | 39/50 | 39/50 |
| Physical playback | 348/406 | 187/205 | 164/201 | 351/406 | 371/406 |

Manual means selecting Standard on direct examples and Phase 16 on physical playback. The direct tests reuse the second Phase 15 direct cohort, including Telugu, English TTS, LA and InTheWild. Four direct TTS samples went to playback and one InTheWild file to call analysis. The physical comparison covers only the 406 eligible recordings from the original 576 attempts. Results for matching routes reuse the previous detector scores. All 58 physical fallback decisions were recomputed, as were direct examples routed to playback. These are detector comparisons before agent review. Manual playback remains preferable when the channel is known. The initial whole-recording approach recognized 255 of 406 physical recordings.

[Summary](../experiments/phase17/summary.json) and [trial-level results](../experiments/phase17/trials.json)

### Owner recordings

| Sample | Selected method | Decision | Synthetic score out of 100 |
|---|---|---|---:|
| [Translator 32.88 s](../output/Phase17/windows/translator2.pdf) | Playback | Likely synthetic | 99.29 |
| [Translator 36.66 s](../output/Phase17/windows/translator3.pdf) | Playback | Likely synthetic | 95.19 |
| [Translator 38.52 s](../output/Phase17/windows/translator1.pdf) | Playback | Likely synthetic | 95.73 |
| [AI file](../output/Phase17/windows/direct_ai.pdf) | Standard | Likely synthetic | 80.62 |
| [Song](../output/Phase17/windows/song.pdf) | Playback | Likely genuine | 14.70 |
| [WhatsApp 60.65 s](../output/Phase17/windows/whatsapp1.pdf) | Call | Likely genuine | 24.08 |
| [WhatsApp 48.86 s](../output/Phase17/windows/whatsapp2.pdf) | Call | Likely genuine | 24.65 |

All seven results reproduced during reanalysis. The shorter WhatsApp file lacks a confirmed human or synthetic label. The song is outside speech training scope and was routed to playback despite being a direct upload. These checks were excluded from fitting and are separate from the benchmark. Scores express model outputs, not probabilities of authenticity.

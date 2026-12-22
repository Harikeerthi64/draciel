# Phase 16 | Physical speaker playback

## Using the application

In Analyze, record or select speech. Choose **Speaker playback · Phase 16** under Analysis mode before starting the investigation. This option is intended for a recording of a loudspeaker, including a phone playing a translator voice into a microphone. A loudspeaker can play either genuine or synthetic speech. The target is the origin of the speech.

Keep **Standard analysis** for a direct call, a WhatsApp file, or speech recorded directly from a person. A stress check on a genuine WhatsApp call returned synthetic in playback mode (86.84/100), while the standard limited-bandwidth model favored genuine speech. The experimental playback path replaces the call and general recording decisions on explicit selection. It keeps the upload checks, speech quality gate, original reference evidence, investigation, human review recommendation and PDF workflow. Reanalysis of old cases preserves their recorded method.

The API accepts POST /api/audio/upload?auto_analyze=true&phase16=true. Phase 15 and Phase 16 cannot be selected together. No filename, upload label, device identifier, language or transcript is used as model input.

## Data and separation

Müller et al., [Replay Attacks Against Audio Deepfake Detection](https://arxiv.org/abs/2505.14862), Interspeech 2025. [ReplayDF dataset and terms](https://huggingface.co/datasets/mueller91/ReplayDF), revision 7e9b4124410455ec7837d69ded6fc8e8eda95292. For non-commercial research. The dataset card specifies CC BY-NC 4.0 and includes a separate ShareAlike mention. Consult the authors before any redistribution. This local experiment uses recorded speech from M-AILABS and MLAAD sources replayed through physical speakers into microphones. It uses no simulated room augmentation and no personal audio in either fit.

The pinned [manifest](../training/phase16_manifest.json) contains 1,728 WAV files from 12 device pairs. It samples equal counts by class, language and device pair before quality screening. Source basenames, WAV hashes, device pair IDs, loudspeaker descriptions and microphone descriptions are disjoint between train, development and test. Two inconsistent metadata folders were discarded. The test uses different recordings and hardware. Human speaker identities, underlying books and text may recur. The four synthetic generator families appear in training as well as testing. The experiment does not establish generalization to unseen synthesis engines.

| Partition | Hardware pairs | Selected | Used | Human used | Synthetic used |
|---|---:|---:|---:|---:|---:|
| Model training | 6 | 864 | 850 | 427 | 423 |
| Fusion fitting | 2 | 288 | 284 | 144 | 140 |
| Held-out test | 4 | 576 | 406 | 205 | 201 |

Training includes S2-010, Sigma SP300, Dell Zylux, Samsung soundbar, Bose Mini II and Creative Pebble playback systems with headset, laptop and lavalier microphones. Development includes Philips playback into an iPhone 13 Pro Max and iiyama playback into a Sennheiser USB microphone. The original test laptop had severe clipping. Two additional held-out pairs were added before fitting. All selected files, including the clipped ones, remain in the denominator for coverage.

## Scoring

The existing preprocessing path decodes, mixes down to mono, resamples to 16 kHz and applies Silero speech detection. Windows of up to three seconds require at least 250 ms of detected speech. Each window is bandpass filtered to 110–7,400 Hz and gain normalized. XGBoost and logistic regression use 890 acoustic features per window. Training balances hardware, language and class, dividing each recording weight among its windows. Each detector margin is clipped to the range from -6 to 6 and averaged using detected speech duration. The fusion weights and bias are learned on the separate development devices by regularized logistic regression with nonnegative weights.

Scores of 50/100 or above favor synthetic speech. Scores are experimental and are not calibrated probabilities. E12 holds the model hashes, margins, speech intervals and reference score. The agent repeats analysis from the source before releasing the estimate. AASIST, Dhwani and the original stack are retained for comparison. A repeatable result can still be wrong.

## Held-out results

| Device pair | Correct / scored | Excluded |
|---|---:|---:|
| ThinkPad P15 built-in speaker and microphone | 2 / 2 | 142 |
| SteelSeries Arctis 3 to MacBook Pro 13 microphone | 129 / 141 | 3 |
| Logitech Z323 to Brio webcam | 124 / 144 | 0 |
| JBL Flip 4 to Yeti USB | 116 / 119 | 25 |
| Total | 371 / 406 | 170 |

The system scored 70.5% of selected test files. Of the 170 exclusions, 166 included clipping and four had only speech-quality issues. Scored accuracy was 91.38%, balanced accuracy 91.36% and ROC AUC 0.971. There were 14 human false alarms and 21 synthetic misses. Across all 576 attempts, 371 received a correct label, 35 an incorrect label and 170 no label. The two scored ThinkPad results are too few to support a device-specific claim.

| Language | Correct / scored | Excluded |
|---|---:|---:|
| English | 66 / 70 | 26 |
| French | 61 / 66 | 30 |
| German | 64 / 68 | 28 |
| Italian | 55 / 67 | 29 |
| Polish | 63 / 68 | 28 |
| Spanish | 62 / 67 | 29 |

The two component models scored 78.82% (XGBoost) and 89.90% (logistic) separately on the same eligible files. The detector benchmark applies the same preprocessing and scoring code as the application. The full API, replay and PDF workflow was separately checked on one held-out English recording from each class. Scores from prior phases on different datasets are not directly comparable. Telugu was not represented in this physical benchmark.

## Owner-supplied checks

These previously examined translator recordings were entirely excluded from model and fusion fitting. They are regression checks, not a blind sample of new translators. All three were classified Likely Synthetic, reproduced on reanalysis and flagged for review. The new English passage was provided as text only and could not be acoustically evaluated.

| Recording | Synthetic score | Report |
|---|---:|---|
| 32.88 seconds | 99.29 / 100 | [PDF](../output/Phase16/ffa3f01731b4490b890a75efbc28d3a6.pdf) |
| 36.66 seconds | 95.19 / 100 | [PDF](../output/Phase16/750fce04d4fc4185b272dfb826ac9cb2.pdf) |
| 38.52 seconds | 95.73 / 100 | [PDF](../output/Phase16/9f30fc12dfee42d4bafb45c69219d7fa.pdf) |

## Reproduction

Use PowerShell 7 and the existing project environment. The setup script checks the pinned file hashes. Training overwrites local Phase 16 weights, so preserve a copy for historical replay before refitting. The offline report command reads the specified SQLite cases and writes fresh reports without changing the saved investigations.

~~~powershell
.\training\setup_phase16.ps1
.\.venv\Scripts\python -m training.phase16_features
.\.venv\Scripts\python -m training.phase16_fit
.\.venv\Scripts\python -m training.phase15_cases --phase16 CASE_ID
.\.venv\Scripts\python -m pytest -q
npm.cmd --prefix frontend run build
~~~

[Metrics by language, generator and hardware](../experiments/phase16/comparison.json) and [per-recording results with quality flags](../experiments/phase16/scores.json).

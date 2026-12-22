# Phase 15 recording experiment

## Question and decision rule

Can the app detect more synthetic speech after speaker playback without increasing human false alarms? The release check compares identical input signals at a fixed 50/100 threshold. For the combined set and the playback subset separately, require higher balanced accuracy, fewer misses, no additional false alarms and no skipped samples. This is a local engineering check. It does not establish performance in the field. Personal recordings are excluded from training, fusion fitting and the release check.

## Detection and evidence

The candidate handles recordings from 12 to 40 seconds inclusive after the existing quality and narrowband checks. Other durations retain their existing analysis. The call specialist retains priority. The candidate takes three inputs.

* A new XGBoost classifier uses all 890 recording features.
* Regularized logistic regression uses changes in cepstral coefficients and distribution statistics. Its scaler is folded into the saved coefficients.
* The deep input is the mean raw AASIST score across overlapping recording windows.

A nonnegative logistic fusion is fitted on development speakers, with regularization on the standardized detector weights. Scores are experimental and are not calibrated probabilities of authenticity. The older fusion including Dhwani is available for comparison. The app records the version, weights, input margins and artifact checksums in E12. Any Phase 15 estimate requires successful reanalysis and manual review. Stored cases keep their original scoring path during validation.

## Data and limits

The acoustic fit uses 1,320 constructed examples, including 1,200 from paired human and synthetic speakers in ASVspoof 2019 LA and InTheWild, plus 120 from ten MLAAD-tiny engines. There are 32 paired training speakers and 15 different development speakers. Development contains 384 examples balanced by corpus, class and direct versus simulated playback. Variants reuse clips within a split. Simulated channels vary speaker response, nonlinear gain, reflections and noise. The held-out channel condition also resamples and colors the noise.

The comparison consists of 50 source examples, each 14 seconds long and evaluated twice. The two conditions share source speech. These are 100 trials, not 100 people.

| Source | Direct examples | Playback examples | Test coverage |
|---|---:|---:|---|
| ASVspoof 2019 LA | 20 | 20 | 10 evaluation speakers with both labels and attacks A07 through A16 |
| InTheWild | 12 | 12 | Six speakers with both labels |
| MLAAD-tiny | 6 | 6 | Chatterbox, DeepGram, Edge-TTS, f5-tts, Facebook MMS and Kokoro |
| Telugu | 12 | 12 | Six FLEURS human mixtures and six IndicSynth FreeVC24 target voices |

Speaker IDs and source IDs are checked across Phase 15 splits where available. Earlier Phase 14 paired ASVspoof speakers and its sampled LA source pool are excluded. Novelty is relative to the new fit. Pretrained detectors and previous project evaluations can have seen related data. Generator splits in MLAAD do not guarantee different underlying reference people or text. The Telugu classes come from separate corpora, so corpus differences can affect scores. FLEURS examples can combine speakers. FreeVC24 is voice conversion. The six TTS generators are an additional test of synthesis. Neither test represents a live translator microphone capture.

The three saved phone-to-microphone translator recordings were analyzed after model fitting. They are regression checks because they were already discussed during development. The application cannot verify their source independently. No text transcript was treated as an audio sample.

## Sources and reproducibility

Use the installed Phase 13 and 14 environment and original local benchmark files. The new public assets total 162 files. Academic use must respect the original licenses. No raw audio is redistributed by these scripts.

* [FLEURS](https://huggingface.co/datasets/google/fleurs) by Google, Telugu development audio, CC BY 4.0.
* [IndicSynth](https://huggingface.co/datasets/vdivyasharma/IndicSynth) by vdivyasharma, Telugu shard 2, CC BY-NC 4.0.
* [MLAAD-tiny](https://huggingface.co/datasets/mueller91/MLAAD-tiny) by mueller91, sampled English WAVs, CC BY-NC 4.0.
* [InTheWild](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild) uses the existing first-shard split. See the local dataset license and the Phase 13 notes.

The setup script pins revisions and SHA-256 values. Run the commands in the project environment in a separate experiment copy when refitting. They write weights and local caches. Rebuild baseline.jsonl from an empty experiment folder after changes to models or preprocessing. The paired speaker exclusion list comes from experiments/phase14/paired_speakers.jsonl.

~~~powershell
.\.venv\Scripts\python -m training.setup_phase15
.\.venv\Scripts\python -m training.phase15_data
.\.venv\Scripts\python -m training.phase15_external
.\.venv\Scripts\python -m training.phase15_deep
.\.venv\Scripts\python -m training.phase15_fit
.\.venv\Scripts\python -m training.phase15_trials
.\.venv\Scripts\python -m training.phase15_evaluate
.\.venv\Scripts\python -m training.phase15_cases CASE_ID
~~~

The case command explicitly runs the candidate, validates the original audio hash, replays the recording and saves a new PDF and score summary under output/Phase15. It leaves the original SQLite history unchanged. The comparison script reports the release check without automatically enabling new weights.

## Follow-up experiment

The first fit had more human false alarms than Phase 14, especially on Telugu. It missed three of three translator recordings. A second fit added 240 training mixtures balanced between Telugu human and converted speech. The human clips come from the previously unused part of the FLEURS Telugu development archive. Converted examples draw from 25 additional target IDs in IndicSynth shard 2. Development fusion gives speakers equal weight within each corpus and channel, penalizes variation in loss across those four groups, and regularizes the intercept. No personal samples or first comparison samples are passed to either fit.

The second comparison uses new LA and InTheWild speakers and six additional generators (Mars5, MeloTTS, Metavoice-1B, Microsoft SpeechT5, OpenVoiceV2 and Bark). Telugu uses the separate FLEURS test archive and IndicSynth shard 14. Converted source and target IDs in this evaluation were withheld from the second fit. FLEURS files do not carry verified speaker IDs in this experiment. Telugu speaker independence cannot be established from the filenames. This check uses the same simulated channel family with new seeds. Both human and fake Telugu data are still confounded with corpus origin.

The pinned setup includes 200 files across both experiments. To reproduce the follow-up after the first comparison, use the commands below. The second cohort builder creates the extra training features and caches Phase 14 predictions without fitting on test data.

~~~powershell
.\.venv\Scripts\python -m training.phase15_second
.\.venv\Scripts\python -m training.phase15_fit --second
.\.venv\Scripts\python -m training.phase15_evaluate --second
.\.venv\Scripts\python -m training.phase15_cases --revision 2 CASE_ID
~~~

## Phone-speaker regression checks

All three recordings were confirmed as translator playback by the project owner. The table shows synthetic scores out of 100. Each version uses 50 as the synthetic cutoff. None of these numbers is a measured probability.

| Duration | Phase 14 | First fit | Second fit | Second fit outcome |
|---|---:|---:|---:|---|
| 32.88 s | 58.33 | 38.12 | 25.81 | Missed |
| 36.66 s | 23.88 | 27.08 | 11.87 | Missed |
| 38.52 s | 23.52 | 44.77 | 36.74 | Missed |

The new models correctly classified the separately supplied AI audio file and the song in both runs. Singing is outside speech training scope. Reanalysis reproduced all five outcomes in both versions and rendered separate reports. Reproducible errors are still errors. These three cases provide no evidence of an improvement on translator playback. The next dataset should include human and synthetic speech actually played through the same devices, with independent speakers, rooms, generators and phones reserved for testing.

## Paired results and release decision

These counts measure model decisions before agent replay. Each column pair uses the same input files. The cohorts differ between the first and second experiments, so compare each fit only with the baseline beside it.

| Correct decisions | Phase 14 on first set | First fit | Phase 14 on fresh set | Second fit |
|---|---:|---:|---:|---:|
| All trials | 71/100 | 80/100 | 65/100 | 88/100 |
| Direct | 44/50 | 39/50 | 39/50 | 46/50 |
| Simulated playback | 27/50 | 41/50 | 26/50 | 42/50 |
| LA | 32/40 | 38/40 | 30/40 | 35/40 |
| InTheWild | 17/24 | 19/24 | 16/24 | 19/24 |
| English TTS only | 6/12 | 8/12 | 7/12 | 11/12 |
| Telugu | 16/24 | 15/24 | 12/24 | 23/24 |

On the fresh set, overall balanced accuracy changed from 66.8% to 88.8%. Across all 44 human trials false alarms decreased from eight to two. Across 56 synthetic trials misses decreased from 27 to ten. On playback alone the second fit caught 22/28 synthetic examples versus 5/28, but mislabeled 2/22 human examples versus 1/22. No samples were skipped. Neither fit passed every release check. The separate real translator results also argue against promotion.

Phase 14 stays the default. After restarting the application, select Try Phase 15 on the Analyze page after recording or choosing a file. This runs revision 2. The corresponding upload query parameter is phase15=true. Use 12 to 40 seconds of speech. Inspect E12 and the review warning. The previous case records are unchanged.

* [First comparison](../experiments/phase15/comparison.json)
* [Fresh comparison](../experiments/phase15/second/comparison.json)
* [Fresh per-trial scores](../experiments/phase15/second/scores.json)
* [32.88 s translator report](../output/Phase15/a9a61e69bcac40e6abb8fbd4c300afc6.pdf)
* [36.66 s translator report](../output/Phase15/630e88eadb1744b4b3db5c0eb103f9a6.pdf)
* [38.52 s translator report](../output/Phase15/12511d3533464d308e68638ff10a11c4.pdf)

# Voice deepfake detection

Phase 1 provides an isolated Windows x64 audio and classical ML environment.
Use Python 3.12.10. In the project root, run these checks in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

To recreate the environment on a fresh checkout, run these commands first.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-lock.txt
```

Set the editor interpreter to `.venv\Scripts\python.exe`. Activation is optional.
Use `imageio_ffmpeg.get_ffmpeg_exe()` for the bundled FFmpeg executable.

## Layout

- backend/ contains Python packages for the API, audio pipeline, detectors, evidence, agents, reporting and database.
- frontend/src/ reserves space for React components, pages and services.
- training/, notebooks/ and experiments/ separate scripts, exploration and generated results.
- datasets/ASVspoof2019_LA/ is the planned location for the extracted LA data. Preserve official splits and protocols.
- models/ holds weights and calibration artifacts. storage/ holds uploads and reports.
- tests/ verifies local audio conversion, MFCC extraction and CPU classifier execution on generated data.

No datasets or pretrained models are included. Keep recordings, reports and credentials out of version control.

## ASVspoof 2019 Logical Access

Source: [Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3336).
The local archive is datasets/ASVspoof2019_LA/LA.verified.zip.
The publisher MD5 is 30c98f11d8b2bc21f2c257bfd78bb5c5.

Run from the project root on Windows to reproduce the dataset preparation.

```powershell
.\.venv\Scripts\python training/download_la.py
.\.venv\Scripts\python training/prepare_la.py
.\.venv\Scripts\python training/preview_la.py
```

Use train.csv for fitting, dev.csv for model selection and calibration, and eval.csv only for final evaluation.
metadata.csv combines all three for auditing. Never randomly split the combined table.
Paths are relative to datasets/ASVspoof2019_LA. Target 0 means bonafide and 1 means spoof.
Keep speaker IDs, file names, attack IDs and labels out of acoustic model inputs.
ASV enrollment files are excluded from the detection manifests. See LA/README.LA.txt for protocol details.
Open preview.html locally to compare two labeled training recordings.

## Phase 3 | Audio input and preprocessing

Install the locked requirements and run the model setup once before testing.
It verifies the Silero VAD 6.3 wheel and extracts only its sequence ONNX model and license.
Inference runs locally with ONNX Runtime on CPU.

```powershell
.\.venv\Scripts\python training/setup_vad.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m backend.preprocessing datasets/ASVspoof2019_LA/LA/ASVspoof2019_LA_train/flac/LA_T_1138215.flac
.\.venv\Scripts\python -m training.audit_audio
```

The single-file command writes a float WAV and report.json under storage/processed/<case_id>.
The audit writes experiments/phase3/audit.csv and summary.json without duplicating the dataset.
The API accepts a local path or uploaded bytes with a filename. Use bytes for untrusted uploads.
No network upload endpoint is needed for local processing.

```python
from backend.preprocessing import prepare_audio
result = prepare_audio("voice.wav")  # or prepare_audio(payload, filename="voice.wav")
print(result.report["quality"])
for segment in result.segments():
    print(segment.shape)
```

- Input limits are 50 MiB, 5 minutes, mono/stereo, 8-96 kHz. WAV, FLAC, MP3 and OGG use SoundFile. M4A uses the first audio track via bundled FFmpeg. Byte hashes refer to the original input. Decoder validation cannot detect every form of damage.
- Output is 16 kHz mono float32. Channel averaging precedes HQ resampling. Preserve amplitudes by default, attenuating out-of-range peaks. Optional --normalize targets 0.95 with at most 4x gain and avoids boosting very quiet signals.
- Sample intervals use inclusive starts and exclusive ends at 16 kHz. Windows last 4 seconds with a 2-second hop. Only the final window may need right zero padding. Keep the unpadded samples for full-recording features. Adapt windows separately to the chosen detector.
- VAD counts 32 ms frames scoring at least 0.5, excluding final padding. Speech is retained with pauses. A review flag means RMS below 0.001, at least 1% of original sample values near full scale (absolute value >= 0.999), under 0.5 seconds detected speech or coverage below 10%. These initial thresholds are heuristics. Keep flagged cases in the benchmark and investigate before making any exclusion decisions.
- The audit uses official labels for counting only. Quality flags, paths, IDs and labels are not authenticity predictions or training features.

## Phase 4 | Acoustic features

Run from the repository root with the Phase 2 manifests, original FLAC files and Phase 3 audit in place.

```powershell
.\.venv\Scripts\python -m training.extract_features --workers 8
.\.venv\Scripts\python -m training.verify_features
```

The first command checks the Phase 3 SHA-256 values on fresh extraction. It reuses batches of up to 1,024 rows in experiments/phase4/cache keyed by code and expected source hashes. For a fresh file audit after changing local data, rerun Phase 3 and regenerate features. The second command checks IDs, order, targets, finite values, column schema and XGBoost DMatrix compatibility. It exports summary.json, training_statistics.csv and a standalone preview.html under experiments/phase4.

Each train/dev/eval NPZ stores X (float32), y (uint8), utterance_id and feature_names. Only X goes into the detector. Label 1 is spoof and 0 is bonafide. Fit on train, select/calibrate on dev and keep eval for final scoring. No imputation, balancing or learned scaling is applied here.

```python
from training.verify_features import load_split
from backend.features import FEATURE_NAMES, extract_features
from backend.preprocessing import prepare_audio

X_train, y_train, ids = load_split("train")
recording = prepare_audio("voice.wav")
row = extract_features(recording.samples, recording.report["sample_rate"])
measurements = dict(zip(FEATURE_NAMES, row.tolist()))
```

### Feature definition

Use one unpadded mono waveform per recording. The audited ASVspoof files already contain 16 kHz mono PCM in range, so extraction skips redundant resampling and VAD. Preserve pauses. No 4-second window padding enters the feature vectors.

- Every 10 ms, analyze a 25 ms Hamming window with a 512-point FFT. Apply 40 triangular mel filters and 40 linear filters separately to power over 0-8 kHz. Use log energies floored at 1e-12 and an orthonormal DCT-II. Retain coefficients 0-19 per bank. Compute first and second temporal derivatives by applying a five-frame regression kernel once and twice, repeating edge values.
- Add power-weighted centroid, bandwidth, 85% rolloff and flatness, plus sign-change rate and RMS on the raw frames.
- Estimate pitch from normalized autocorrelation on 40 ms frames every 20 ms. Search 40-266 sample lags. Select the earliest local peak within 95% of the strongest, requiring peak correlation >=0.6 and RMS >0.0001. This heuristic can make octave errors. Its voiced fraction differs from Silero speech coverage.
- Use complete frames, padding only recordings shorter than one analysis frame. Aggregate each of 127 tracks with mean, population standard deviation, minimum, maximum, median, skewness and excess kurtosis. Near-constant tracks get zero standardized moments. Summarize pitch on voiced frames only, using zeros if there are none. Append the voiced fraction for 890 columns total.

Training-only charts are descriptive. Acoustic correlations can reflect recording conditions or generator artifacts and do not establish authenticity.

## Phase 5 | Classical ML detectors

Use the locked environment. Commands run from the repository root. Training replaces model bundles and evaluation replaces score files.

```powershell
.\.venv\Scripts\python -m training.train_ml
.\.venv\Scripts\python -m training.evaluate_ml
.\.venv\Scripts\python -m backend.detectors.ml "voice.wav" --model xgboost
```

Use backend.detectors.ml.predict_audio(path) or predict_audio(payload, filename="voice.wav", name="forest"). Quality flags trigger review before scoring new uploads. Benchmark evaluation scores every official trial, including flagged recordings. The detector returns ML evidence only. No forensic decision or speaker identification is performed.

- Training uses class-balanced logistic regression with a train-only scaler, a 200-tree balanced-subsample random forest, and balanced XGBoost at depths 4 and 7 with early stopping on selection log loss.
- Development speakers were partitioned with seed 42, balancing genuine-only speakers and speakers with both classes. Eight speakers selected the lowest interpolated EER (ties retain the first candidate), six fitted sigmoid calibration, and six set each raw cutoff nearest equal false-positive and miss rates. Predict synthetic at or above the cutoff. Do not use a universal 0.5 threshold.
- models/ml/selection.json records trials and speaker groups. Omit --model for the development winner. Model bundles include the calibrated mapping, raw threshold and feature order. Only load trusted joblib artifacts. The standalone XGBoost JSON does not include the calibration or threshold.
- experiments/phase5/comparison.html displays evaluation results. metrics.csv includes Brier errors before and after calibration. evaluation_predictions.csv contains scores for each recording, and attack_recall.csv gives the fraction detected per spoof type. Use raw margins for ROC and EER. The test EER is a descriptive statistic and never resets deployment thresholds.
- Calibration worsened Brier errors on held-out attacks. Do not rely on estimated probabilities as real-world confidence. A17 and A18 had especially low recall. Further tuning requires independent validation.

## Phase 6 | Pretrained AASIST

The original network, configuration, license and notices are in backend/detectors/aasist from [NAVER AASIST](https://github.com/clovaai/aasist/tree/a04c9863f63d44471dde8a6abcb3b082b07cd1d1). Use the regular Phase 1-5 environment plus the separate GPU dependency list. On a CPU-only system use the CPU build of torch 2.8.0 instead. The network is frozen. Only the score calibrator and classification threshold are estimated here.

```powershell
.\.venv\Scripts\python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-dl.txt
.\.venv\Scripts\python -m training.setup_aasist
.\.venv\Scripts\python -m training.evaluate_dl --device cuda --batch-size 12
.\.venv\Scripts\python -m backend.detectors.dl "voice.wav"
```

Run from the repository root after Phases 3 and 5. The evaluator verifies input hashes against the Phase 3 audit on fresh scoring. Cached blocks in experiments/phase6/cache are keyed by input manifests, device, batch size, checkpoint and scoring version. Use a fresh cache after implementation or local audio changes. Rows are aligned to the Phase 5 evaluation predictions by recording ID, attack and label. The official benchmark includes all trials, even those that would need a quality review for a new upload.

- Input is raw 16 kHz mono audio. Use the first 64,600 samples (4.0375 s) or repeat the entire short signal cyclically to length. The official genuine logit is negated to align with our synthetic-positive convention.
- A sigmoid estimated on development calibration speakers maps scores to experimental probabilities. A separate development group sets the raw cutoff nearest equal false-positive and false-negative rates. Both groups follow Phase 5. Calibration parameters in models/aasist/calibration.json are bound to the checkpoint digest. The evaluation EER is interpolated across thresholds, not the error rate at the frozen cutoff.
- For new files use backend.detectors.dl.predict_audio(path) or predict_audio(payload, filename="recording.wav"). Pass detector=AASIST() to reuse an instance across calls. The top-level score covers the benchmark prefix only. For longer files review segments and segment_disagreement. Windows overlap by half and the final window aligns to the end, so it can overlap more. Local scores have no independent localization validation. Quality flags cause abstention before inference.
- experiments/phase6 contains the four-model comparison, development scores, evaluation predictions and attack-specific recall. Class 1 is synthetic in exported targets and decisions. No evaluation trial is used to fit the local threshold or sigmoid. External datasets are still needed to assess transfer to modern voices.

## Phase 7 | Fusion and evidence

Run from the repository root after Phases 5 and 6 with both sets of dependencies installed.

```powershell
.\.venv\Scripts\python -m training.train_fusion
.\.venv\Scripts\python -m training.evaluate_fusion
.\.venv\Scripts\python -m training.fusion_report
.\.venv\Scripts\python -m backend.evidence "voice.wav"
```

The first command writes models/fusion/config.json with model fingerprints, order, weights, thresholds and the development selection. Regenerate Phase 6 scores and refit fusion if base models change. Only load trusted model bundles. The CLI writes one case JSON under storage/evidence. For in-memory uploads use backend.evidence.collector.analyze(payload, filename="clip.wav"). Reuse an AASIST instance via detector= for multiple recordings.

### Protocol

The base detectors and calibrators remain fixed. We reuse the Phase 5 development roles. On 9,658 selection trials, four grouped folds each hold out one mixed speaker and one genuine-only speaker. This cross-validation covers the fusion layer only. Base models previously used development data for selection. Compare equal probability averages for each classical model with AASIST, a four-way mean, a blend varying AASIST weight from 10% to 90% in 10-point increments with the rest split equally, and logistic stacking on standardized raw scores. Choose lowest pooled out-of-fold EER with Brier score as tiebreaker. Refit on selection rows and fold standardization into the stack coefficients. Use 7,593 separate threshold trials for the nearest equal-error cutoff. Stack thresholds are in logit units. Averages use the probability scale.

Evaluation reuses the aligned Phase 6 predictions for all 71,237 trials. The Phase 7 results are comparisons on a previously inspected benchmark. Further development needs independent validation. The selected stack did worse than AASIST on EER and recall, despite fewer false alarms. Avoid treating the fused probability as reliable confidence. The review simulation only checks four-way agreement with the selected fusion decision. It excludes quality and segment flags because the benchmark contains prefix scores only.

### Evidence schema v1

E01 original file and SHA-256, E02 quality, E03 processing history and speech sample ranges. Quality review stops inference. Otherwise E04-E07 hold logistic, forest, XGBoost and AASIST results. E08 contains all acoustic measurements. E09 contains the ten largest absolute native TreeSHAP contributions, bias and remaining contribution sum for the XGBoost raw margin only. These describe the detector, not physical proof of synthesis. E10 tracks support and conflicts relative to stacking. E11 holds the candidate outputs and selected formula. New recordings with conflicting detector or segment decisions are marked inconclusive. Later AASIST windows are exploratory. No risk agent or LLM is involved in this assessment.

Find comparison.html, metrics.csv, predictions.csv, review.json, attack_recall.csv and three sample cases (genuine.json, synthetic.json, conflict.json) in experiments/phase7.

## Phase 8 | LangGraph investigation

Install requirements-lock.txt alongside the Phase 6 dependencies. Use the saved Phase 7 packages and matching detector artifacts. Run from the project root.

```powershell
.\.venv\Scripts\python -m training.investigate_examples
.\.venv\Scripts\python -m backend.agents experiments/phase7/conflict.json --source datasets/ASVspoof2019_LA/LA/ASVspoof2019_LA_eval/flac/LA_E_8339197.flac
.\.venv\Scripts\python -m pytest tests/test_agents.py -q
```

In Python use backend.agents.workflow.investigate(package, source=path). The source path is optional and must come from the caller. The CLI saves a separate JSON in storage/investigations. The examples runner saves reports and a Mermaid graph in experiments/phase8. Keep the original evidence alongside its investigation and join using case_id. No LLM or external API key is required. These are deterministic tool-using agents coordinated by a compiled LangGraph StateGraph.

1. Evidence Analysis checks header, speech intervals, quality flags, feature schema and TreeSHAP reconstruction. Insufficient audio skips detector checks.
2. Cross-Validation checks detector artifact hashes, re-scores stored features with the three ML models, recomputes native XGBoost contributions and six fusion methods, and checks AASIST segment timing, scores, calibration, labels and the Phase 7 assessment. Model fingerprints are checked against local artifacts. This checks consistency and does not authenticate the recording.
3. Verified model or segment conflict triggers one extra inspection. If supplied, the original file must match E01 before the pipeline reruns. Agreement on replay only establishes reproducibility. Missing audio leaves the conflict unresolved.
4. Risk Assessment assigns low or high synthetic-speech risk only for internally consistent unanimous genuine or synthetic results matching the selected fusion and consistent windows. Unresolved conflicts receive medium risk and an inconclusive decision. Quality failures, inconsistent evidence or failed replay receive undetermined risk. Categories are provisional policy rules without population calibration. Low risk cannot guarantee authenticity.

The saved upload duplicates the synthetic example by audio hash. The controlled mixture is a separate routing test. It repeats each of LA_E_4581379 and LA_E_2834763 to 64,600 samples then concatenates them. Its three overlapping windows do not establish localization accuracy. The examples test workflow behavior only. They do not measure detection accuracy.

## Phase 9 | Forensic analysis

Run in the project environment with Phase 7 model artifacts and Phase 8 investigation records.

```powershell
.\.venv\Scripts\python -m training.assess_examples
.\.venv\Scripts\python -m backend.forensic experiments/phase7/conflict.json experiments/phase8/conflict.json --source datasets/ASVspoof2019_LA/LA/ASVspoof2019_LA_eval/flac/LA_E_8339197.flac
```

The examples runner creates experiments/phase9/index.html, summary.json and separate JSON records. The single-case CLI accepts one or more matching investigation files after the evidence path and writes to storage/assessments. Without --source the current source check is marked not_supplied. The code never resolves a source path from untrusted JSON.

Use backend.forensic.assessment.assess(package, investigation, source=path, additional_runs=()) in Python. It checks the case ID, Phase 8 findings and decision, evidence references, policy, agent route and chronology. It reruns consistency checks against local model artifacts. Audio replay remains a historical Phase 8 result. Phase 9 checks source bytes without rerunning waveform inference. Unverified or contradictory inputs fail validation. A valid insufficient-quality report carries only the available E01-E03 findings.

The evidence_index maps each evidence ID to a JSON pointer. Decision references are authoritative for downstream reporting. Supporting and conflicting detectors are relative to the selected fusion output. Model score estimates must not be converted into an overall confidence. SHA-256 input digests use sorted compact UTF-8 JSON with ensure_ascii=False. The assessment digest covers the same serialization excluding assessment_sha256. Digests detect content changes against a trusted reference and do not provide a digital signature or chain of custody.

## Phase 10 | Local explanations

Use the portable Windows AMD64 build from [Ollama v0.40.23](https://github.com/ollama/ollama/releases/tag/v0.40.23) in .venv/ollama. The tested ZIP SHA-256 is c43626a8ce01eb4c7b87cc2feca472871ce4acf040c8a3ddccde176e02af8358. The project launcher serves only on 127.0.0.1:11434, disables cloud features and uses models/ollama for model files. If the server is down, start it in a separate PowerShell window.

```powershell
.\training\serve_ollama.ps1
```

The model has already been downloaded locally. On a new setup, run the pull command once after launching the server. Generate all examples or one assessment from the project root.

```powershell
.\.venv\ollama\ollama.exe pull qwen2.5:3b
.\.venv\Scripts\python -m training.explain_examples
.\.venv\Scripts\python -m backend.generative_ai experiments/phase9/conflict.json --require-ollama
```

The example runner requires successful local inference. View experiments/phase10/index.html or read its per-case JSON files. The single-case CLI writes to storage/explanations. For programmatic use call backend.generative_ai.explanation.explain(report, require_ollama=True) with a trusted Phase 9 JSON object. Without strict mode, model or validation failure produces a labeled template_fallback. An invalid input assessment is rejected before generation.

The model receives selected decisions, agreement and window flags, without original audio, paths or case identifiers. It generates short summary and technical text within a per-case grammar. A second call to the same model checks consistency, with one retry. This check is not independent verification. Code renders the evidence notes, risk category, numeric values, citations, limitations and segment details. The phase preserves the existing decision and adds no detector vote. The assessment digest binds each explanation to its input but is not a signature.


## Phase 11A | Local FastAPI backend

See [service startup, API routes, case history and data retention](docs/backend.md). Open [interactive API docs](http://127.0.0.1:8000/docs) when running.

## Phase 11B | VoxTrace web interface

Start Ollama and FastAPI as described above. In another PowerShell window, run these commands from the project root with Node.js 22.12+ and npm. Run `npm.cmd ci` only for a new checkout or after dependency changes.

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev
```

Open [the dashboard](http://127.0.0.1:5173/). Vite proxies `/api` to FastAPI on 127.0.0.1 port 8000. For a local production build, stop the development server and run `npm.cmd run build` followed by `npm.cmd run preview` in the frontend folder. Both servers use the same port.

Use Analyze audio to preview an upload or a microphone recording before submitting it. Open a saved investigation from History to review Detection results, Evidence explorer, Agent investigation and Forensic report for the same case. Export JSON includes case details. Use Print to save a PDF through the browser. Keep case files and exports private.

## Phase 11C | Downloadable forensic reports

After updating an existing installation, install the updated requirements and restart FastAPI. In History, open a completed case, select Forensic report, then Download PDF. The local service renders the assessment and evidence appendix on demand. No new inference or database write is needed for export. JSON export preserves the full structured record, including segment details.

The PDF lists synthetic estimates separately from raw score thresholds and identifies the explanation source. A failed quality check leaves predictions unavailable. Hashes support consistency checks against the source and assessment. The PDF is unsigned. Removing a case does not remove downloaded copies. Unsupported characters in filenames appear as Unicode escapes.

### Repeating the checks

Run these from the project root with FastAPI running and at least one completed case.

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m training.verify_api
npm.cmd --prefix frontend run build
```

The verifier checks up to 100 completed cases, including the source audio, JSON records, hashes and PDF text. It saves results in experiments/phase11c/verification.json. For a browser test, upload experiments/phase8/controlled_mixture.wav, start analysis, reopen it from History, inspect each case page and download the report. Expect an inconclusive result with medium risk for this sample using the current models. Each submission adds a case.

## Phase 13 | Full-recording detection and review

See [training, evaluation and limitations](docs/phase13.md). On the original local app, new uploads use the installed Phase 13 models. Existing investigations retain their historical results. A likely class can carry a review recommendation. Inspect E12 and the agent trace before relying on the estimate.

## Phase 14 | Speaker playback

New 12 to 40 second recordings can use [experimental playback fusion](docs/phase14.md). Restart the local backend after updating. Existing cases retain their original decisions.

## Phase 15 | Experimental detection and learned fusion

[Phase 15 training, paired tests and translator results](docs/phase15.md) describes both revisions. After choosing or recording 12 to 40 seconds of speech, select Try Phase 15 to test revision 2. Standard analysis keeps the existing policy. Real translator playback remains unreliable.

## Phase 16 | Physical speaker playback

Choose **Speaker playback · Phase 16** under Analysis mode when a microphone captured a voice playing on another device. Keep Standard analysis for direct speech or calls. See [the physical recording evaluation, limitations and translator reports](docs/phase16.md).

## Phase 17 | Automatic selection

The Analyze page defaults to Automatic selection. The app estimates the channel and chooses standard, narrowband call or physical playback analysis. Manual selection remains available. Read the [routing rules, tests and limitations](docs/phase17.md).
#   d r a c i e l  
 
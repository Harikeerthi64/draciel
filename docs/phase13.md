# Full-recording assessment

Phase 13 separates the estimated class from the review recommendation. When the quality checks pass, the recording model can assign Likely Genuine or Likely Synthetic even if the original detectors disagree. Conflicts, a score from 35 to 65 inclusive and inconsistent multilingual segments trigger a replay and a recommendation for human review. A changed or unavailable replay withholds the class. Insufficient quality still stops analysis.

The score uses a 50-point threshold on a 0–100 sigmoid scale. It has no established interpretation as a real-world probability. Old cases retain their original decisions and evidence. Reopen a new case in History to see E12. The original four-way stack and its votes remain reference evidence. The language model only explains the decision.

## Data and model provenance

[InTheWild](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild) is an English speech benchmark. This project repurposes a subset of its first shard for training and reserves separate speakers for evaluation. These results are therefore a local experiment, not published benchmark numbers. The [Dhwani model card](https://huggingface.co/ayush2635/Dhwani-Multilingual-Deepfake-Audio-Detection-Model) describes the multilingual model and its limitations. The model files stay local. No user recordings are used to train or fit weights.

The new XGBoost model fits 1,774 InTheWild and 1,300 ASVspoof LA training examples plus one noise and MP3 variant of each. The original feature vector has 890 components. The new nonnegative logistic fusion combines the new XGBoost margin, the average of all AASIST raw window scores, and the speech-duration-weighted mean of clipped Dhwani logits. Dhwani examines up to three seconds per window and skips windows with less than 250 ms of detected speech. The development fit used 237 of 240 sampled clips. Equal weighting by corpus and class limits the impact of the sample mix.

## Frozen comparison

| Evaluation sample | Usable | Reference stack balanced accuracy | Full-recording balanced accuracy | False alarms | Missed spoofs | Review recommended |
|---|---:|---:|---:|---:|---:|---:|
| InTheWild | 117 of 120 | 48.28% | 88.84% | 3 of 59 | 10 of 58 | 111 |
| ASVspoof LA | 80 of 80 | 97.50% | 96.25% | 0 of 40 | 3 of 40 | 56 |

The comparison uses binary model outputs before replay, on the same eligible rows. The older unanimous policy would issue 55 labels on InTheWild and 64 on ASVspoof. The review counts simulate complete evidence and successful replay. The new approach offers more labels but still recommends frequent review. ASVspoof evaluation data had been inspected in prior phases. Neither benchmark establishes accuracy on Telugu conversations, mixed music, or unseen synthesis systems.

## Reproduction

Use the Phase 11 environment and saved models. Run these commands from the project root in PowerShell. Retraining writes local artifacts. Keep backups of deployed weights before refitting. The trial cache is specific to these model versions and preprocessing settings. Rebuild it after changing either.

```powershell
.\.venv\Scripts\python -m pip install -r requirements-phase13.txt
.\training\setup_wild.ps1
.\training\setup_dhwani.ps1
.\.venv\Scripts\python -m training.phase13_acoustic
.\.venv\Scripts\python -m training.phase13_samples
.\.venv\Scripts\python -m training.phase13_fit
.\.venv\Scripts\python -m training.phase13_fit --evaluate
.\.venv\Scripts\python -m training.phase13_telephone
.\.venv\Scripts\python -m training.phase13_calls
.\.venv\Scripts\python -m pytest -q
```

Results are under experiments/phase13. The local API reads saved artifacts at startup or first use. Restart it after model changes. If decision.json is absent, the original policy remains available. Run the updated application in the original workspace on ports 5173 and 8000.


## Limited-bandwidth calls

A separate XGBoost model handles long signals with very little energy above 4 kHz. Its decision is independent of the filename and class label. The routing heuristic requires 12–65 seconds, a fraction below 0.0001 of signal power above 4 kHz, and at least a 30-fold power difference between the 3–4 kHz band and the band above 4 kHz. It can miss calls or route other filtered audio. The specialist uses a common bandwidth and the same 890-feature extractor. Its margin sets the suggested class with zero as the cutoff. Full-recording fusion remains visible for comparison. The system always recommends review and requires successful replay on this path.

The short telephone experiment simulated an 8 kHz channel. A first phone model still misclassified the supplied human conversation. The longer model trained on 480 simulated 12–60 second calls, with human and synthetic classes balanced. It concatenates clips of one class with pauses, gain changes, noise, high-pass filtering and telephone encoding. MP3 conversion applies to a subset of training calls and all test calls. The evaluation uses other speakers and source clips, with possible reuse within a split. No personal audio entered either fit.

Of 160 simulated test calls, the routing heuristic detected only 20. The long model classified 19 of those 20 correctly. Directly applying the model to all 160 gave 154 correct versus 133 for the short phone model. These are artificial conditions. The 117-clip and 80-clip comparison above concerns general fusion before the specialist. It does not evaluate the complete routed application.

The supplied conversation revealed the bandwidth problem and motivated the call experiment. The three requested examples are development checks, not a blind test. Songs with accompaniment remain outside the speech training scope. The next test should use consented, independent phone recordings and AI-generated speech transmitted through the same channels.

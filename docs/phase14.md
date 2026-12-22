# Phase 14 speaker playback

The detector estimates speech origin. Either a human recording or generated speech can be played over a speaker. The app does not infer the playback device or use filenames, case IDs or user labels to decide speech origin.

## Decision

The original quality checks and limited-bandwidth call path still take priority. For other recordings lasting 12 through 40 seconds, the new XGBoost detector uses the same 890 recording features. Its margin is converted to a score with a sigmoid.

1. A room model score at or below 10 or at or above 90 on a 100-point scale gets equal weight with the Phase 13 score.
2. Otherwise, for a Phase 13 score from 35 through 65, the adapted acoustic detector can corroborate the reference stack. If their labels agree, average the original score and the sigmoid of the adapted acoustic margin.
3. Otherwise keep the original score. Scores of 50 or higher favor synthetic speech.

These are experimental rules. The second rule increases the weight of a detector already used in Phase 13. Agreement among related acoustic models is not independent confirmation. All Phase 14 results require review and successful source reanalysis. The E12 room field records the branch, model checksum, original score and specialist score. Previously saved evidence uses its original logic.

## Evaluation

Training used 720 mixtures of ASVspoof LA and InTheWild clips from the Phase 13 training pools. Half had simulated speaker filtering, nonlinear gain, decaying room reflections and microphone noise. Both classes used the same channel distribution. No personal recordings entered training. The separate acoustic comparison on 240 mixtures is in experiments/phase14/comparison.json.

A second experiment used 64 new mixtures from the test pools and included the existing deep models. The score comparison is before agent replay. Each condition has 16 human and 16 synthetic examples.

| Condition | Phase 13 correct | Phase 14 correct | Phase 14 human false alarms | Phase 14 missed synthetic |
|---|---:|---:|---:|---:|
| Simulated playback | 19/32 | 23/32 | 0/16 | 9/16 |
| Direct mixtures | 25/32 | 32/32 | 0/16 | 0/16 |
| Combined | 44/64 | 55/64 | 0/32 | 9/32 |

These are development checks. Some early trials and the reported phone example informed the rules. Mixtures can reuse source clips within a split and concatenate different speakers. Simulations do not establish performance on real phones or translator engines. The 32.88 second example changed through acoustic corroboration. The playback detector itself favored genuine speech. The second microphone example remained on the genuine side. Independent recordings with confirmed labels across devices, languages and generators are needed.

## Running locally

Use the Phase 13 environment. The included model is pinned in backend/detectors/room.py. Retraining replaces the model file. Back up the original and verify its replacement checksum before deployment.

~~~powershell
.\.venv\Scripts\python -m training.phase14_room
.\.venv\Scripts\python -m training.phase14_compare
.\.venv\Scripts\python -m training.phase14_metrics
.\.venv\Scripts\python -m pytest -q
~~~

To reanalyze a stored recording, run the following with its case ID. A separate PDF goes into output/Phase14. This leaves the case history unchanged.

~~~powershell
.\.venv\Scripts\python -m training.phase14_reanalyze CASE_ID
~~~

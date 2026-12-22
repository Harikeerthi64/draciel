# Audio conversion sensitivity

All three supplied files were 44.1 kHz. The SHA-256 values matched the existing local cases. The original detectors reproduced the saved decisions. Reference labels come from the user. The reruns used the evidence collector and agent graph without modifying case history.

| Source | Reference | Original result | Updated result | Updated synthetic votes | AASIST windows voting synthetic |
|---|---|---|---|---:|---:|
| WhatsApp conversation | Human | Likely synthetic | Inconclusive | 3/4 | 30/30 |
| Song with accompaniment | Human | Inconclusive | Inconclusive | 1/4 | 10/10 |
| AI voice | Synthetic | Inconclusive | Inconclusive | 2/4 | 8/18 |

Overlapping windows are correlated. Only the first contributes to fusion. A conflict across windows triggers review. No thresholds, labels, classifiers or review rules changed.

## Paired experiment

Run .\.venv\Scripts\python -m training.check_codec from the project root. The script selects 50 genuine and 50 spoof LA evaluation clips with seed 42, upsamples each to 44.1 kHz, writes WAV and MP3 variants in memory, then processes them with the application. This isolates the effect of conversion on benchmark material. AASIST uses its first window. These counts refer to stacking alone, before review.

| Variant | Original stack false alarms / 50 | Updated false alarms / 50 | Original stack misses / 50 | Updated misses / 50 |
|---|---:|---:|---:|---:|
| WAV | 46 | 0 | 0 | 3 |
| MP3 | 48 | 0 | 0 | 2 |

AASIST voted genuine for all 50 genuine controls in each condition, so none received unanimous synthetic votes even under the original conversion. This test does not explain all of the WhatsApp error. It measures sensitivity on a small sample used to choose the change. It cannot establish accuracy for new calls, music or AI generators.

The new FFT path preserves more of the upper band below 8 kHz. Conversion cannot restore frequencies already lost. The native 16 kHz path stays unchanged. For an independent assessment, use different speakers and generators, include matched codecs for both classes and evaluate songs separately. Report false alarms, misses and review coverage before any change to thresholds.

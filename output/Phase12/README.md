# VoxTrace defense materials

Start with VoxTrace-report.pdf. The Word copies are editable. The presentation is a separate editable Spaces deck with speaking cues and source notes. Export it to PowerPoint from Spaces for offline presentation.

## Demonstration
Use Example-case.pdf when the application is offline. For a live demonstration, follow section 11 of the report. The controlled case includes genuine and synthetic speech and should receive an inconclusive assessment. Keep the case identifier and recording metadata private when sharing materials outside the project.

## Architecture
The diagrams directory contains print PDFs, high-resolution PNGs and editable Mermaid sources (.mmd). The pipeline shows the normal path. A quality failure bypasses model inference. The investigation diagram shows the optional recheck. The storage diagram shows logical ownership, with one artifact per case and kind.

## Evaluation
- Results.pdf reproduces sections 7–9 of the report, retaining original page numbers.
- metrics.csv contains all ten methods. Rates are fractions from 0 to 1. Synthetic is positive. TN and FP count genuine trials. FN and TP count spoof trials.
- attack_recall.csv gives the fraction of each attack detected, with 4,914 trials per attack. eer.png compares equal error rates.
- summary.json gives split sizes and feature checks. review.json concerns the agreement simulation only. accepted_genuine and accepted_synthetic count true classes in the accepted subset.
- verification.json records five application cases, including a repeated controlled recording. These cases test software behavior.
- To rerun the numerical checks from the original project root, use the project environment and run python -m output.Phase12.evaluation.check. This reads the original experiments/phase7 predictions and metric tables. The archive excludes raw audio, trial-level prediction files and model weights.


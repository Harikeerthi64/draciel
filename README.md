# DRACIEL — AI-Powered Voice Deepfake Detection & Forensic Analysis

**An explainable, multi-model system for detecting synthetic and manipulated speech.**

DRACIEL is a local-first voice deepfake detection and forensic analysis platform designed to examine audio recordings using acoustic feature extraction, machine learning, deep learning and agent-based investigation.

It combines multiple detection approaches with structured evidence collection, consistency checks and forensic report generation to help users investigate potentially manipulated voice recordings.

The platform includes **VoxTrace**, a web-based interface for audio analysis, investigation history and forensic reporting.

---

## Key Features

- **Multi-model detection:** Combines Logistic Regression, Random Forest, XGBoost and pretrained AASIST.
- **Audio preprocessing:** Handles WAV, FLAC, MP3, OGG and M4A inputs with validation, resampling and voice activity detection.
- **Acoustic feature extraction:** Extracts MFCC, LFCC, spectral characteristics, pitch and statistical measurements.
- **Model fusion:** Compares individual detector outputs and combines evidence using learned fusion.
- **Agentic investigation:** Uses LangGraph-based agents for evidence analysis, cross-validation and risk assessment.
- **Explainable results:** Includes TreeSHAP-based explanations for XGBoost predictions.
- **Local AI explanations:** Uses Ollama with Qwen2.5 for generating structured explanations.
- **Forensic evidence:** Maintains evidence records, processing history, hashes and investigation references.
- **PDF reports:** Generates downloadable forensic reports.
- **Interactive dashboard:** VoxTrace supports audio uploads, microphone recordings, case history and report exploration.
- **Automatic analysis selection:** Supports different analysis routes for standard speech, narrowband calls and physical speaker playback.

## System Architecture

```mermaid
flowchart TD
    A[Audio Input / Recording] --> B[Audio Validation & Preprocessing]
    B --> C[Acoustic Feature Extraction]
    B --> D[AASIST Deep Learning]
    C --> E[Classical ML Detectors]
    E --> F[Model Fusion]
    D --> F
    F --> G[Evidence Collection]
    G --> H[LangGraph Investigation Agents]
    H --> I[Forensic Assessment]
    I --> J[Local AI Explanation]
    J --> K[Forensic Report]
    K --> L[VoxTrace Dashboard]
```

## Technology Stack

| Component | Technologies |
|---|---|
| Programming language | Python 3.12 |
| Backend | FastAPI |
| Frontend | React, Vite |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch, AASIST |
| Audio Processing | SoundFile, FFmpeg, ONNX Runtime |
| Voice Activity Detection | Silero VAD |
| Agent Framework | LangGraph |
| Explainable AI | SHAP / TreeSHAP |
| Local LLM | Ollama, Qwen2.5 |
| Testing | Pytest |
| Data Processing | NumPy, Pandas |

## Detection Pipeline

### 1. Audio preprocessing
- Validates uploaded audio files.
- Converts supported formats into 16 kHz mono audio.
- Performs quality assessment and speech activity analysis.
- Records source hashes and processing information.

### 2. Acoustic feature extraction
Extracts audio characteristics including:
- MFCC and LFCC coefficients.
- Spectral centroid, bandwidth and rolloff.
- Spectral flatness and zero-crossing rate.
- Pitch-related measurements.
- Statistical summaries of acoustic features.

### 3. Machine learning detection
Implements three classical machine learning approaches:
- Logistic Regression
- Random Forest
- XGBoost

### 4. Deep learning detection
Integrates the pretrained AASIST architecture for audio spoofing detection.

### 5. Evidence fusion
Combines detector outputs and evaluates agreement, disagreement and segment-level evidence.

### 6. Agent-based investigation
LangGraph coordinates deterministic investigation stages to examine evidence consistency, model outputs and unresolved conflicts.

### 7. Forensic reporting
Produces structured investigation records and downloadable PDF reports with supporting evidence and limitations.

## Project Structure

```text
DRACIEL/
│
├── backend/
│   ├── agents/
│   ├── detectors/
│   ├── evidence/
│   ├── forensic/
│   ├── generative_ai/
│   └── preprocessing/
│
├── frontend/
│   └── src/
│
├── training/
├── experiments/
├── notebooks/
├── models/
├── tests/
├── docs/
├── storage/
│
├── requirements.txt
├── requirements-lock.txt
├── requirements-dl.txt
└── README.md
```

*The structure above highlights the main project areas; individual modules and files may vary.*

## Installation and Setup

### Prerequisites

- Windows 10/11 (64-bit)
- Python 3.12.10
- Node.js 22.12 or later
- npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/Harikeerthi64/draciel.git
cd draciel
```

### 2. Create the Python environment

```powershell
py -3.12 -m venv .venv
```

### 3. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-lock.txt
```

For GPU-based deep learning dependencies, refer to `requirements-dl.txt` and the AASIST setup instructions.

### 4. Configure the frontend

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Open the frontend at:

http://127.0.0.1:5173/

For backend startup, API configuration and complete application instructions, see [Backend Documentation](docs/backend.md).

## Dataset and Evaluation

DRACIEL uses the **ASVspoof 2019 Logical Access (LA)** dataset for its initial model development and evaluation workflow.

Dataset source: [ASVspoof 2019 – Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3336)

The evaluation workflow maintains separate training, development and evaluation splits.

- Training data is used for model fitting.
- Development data is used for model selection and calibration.
- Evaluation data is reserved for final benchmark evaluation.

The project also includes attack-specific evaluation, model comparisons, calibration analysis and investigation examples.

## Documentation

The repository contains detailed implementation documentation organized by development phase.

| Documentation | Description |
|---|---|
| [Backend](docs/backend.md) | API, startup, routes and data retention |
| [Phase 13](docs/phase13.md) | Full-recording detection and review |
| [Phase 14](docs/phase14.md) | Experimental speaker playback |
| [Phase 15](docs/phase15.md) | Experimental detection and learned fusion |
| [Phase 16](docs/phase16.md) | Physical speaker playback analysis |
| [Phase 17](docs/phase17.md) | Automatic analysis selection |

Additional phase-specific implementation and evaluation records are available in the `experiments/` and `docs/` directories.

## Testing

Run the backend tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Check Python dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip check
```

Build the frontend:

```powershell
npm.cmd --prefix frontend run build
```

## Important Limitations

- Benchmark performance does not guarantee accuracy on real-world recordings.
- Detection models can struggle with unseen voice generators, codecs, languages and recording environments.
- Some experimental playback and fusion approaches require further independent validation.
- Estimated probabilities must not be interpreted as verified confidence.
- A low synthetic-speech risk does not guarantee that a recording is authentic.
- DRACIEL is an investigative support system, not a definitive authentication authority.

## Security and Privacy

- Audio processing is designed for local execution.
- Recordings, reports and private case data should remain outside version control.
- Do not commit API keys, credentials, private recordings or downloaded model weights.
- Only load trusted model artifacts.
- Hashes support integrity checks but do not independently establish a legal chain of custody.

## Future Scope

- Evaluation on additional real-world and unseen spoofing datasets.
- Improved generalization to modern voice cloning and speech synthesis systems.
- Stronger independent validation of playback-based detection.
- Improved localization of manipulated audio segments.
- Further improvements to explainability and forensic evidence verification.

## Author

**Keerthi Akula**

GitHub: [@Harikeerthi64](https://github.com/Harikeerthi64)

---

*DRACIEL — Investigating synthetic voices through machine learning, deep learning and explainable forensic analysis.*



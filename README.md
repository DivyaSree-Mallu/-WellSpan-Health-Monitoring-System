# Wellspan-Health-Monitoring

### Intelligent Multi-Sensor Health Monitoring and Patient Safety Alert System

![Python](https://img.shields.io/badge/Python-3.12-blue) ![ML](https://img.shields.io/badge/ML-Scikit--learn-orange) ![Tests](https://img.shields.io/badge/Local%20tests-9%20passed-brightgreen) ![Deployment](https://img.shields.io/badge/Deployment-Render-purple)

**B.Tech Final-Year Major Project**

[Live demonstration](https://wellspan-5-3-final.onrender.com) | [Source repository](https://github.com/DivyaSree-Mallu/Wellspan-Health-Monitoring)

## Overview

Wellspan is a software-based healthcare monitoring and patient safety research prototype combining simulated sensor inputs, recorded physiological datasets, machine learning, interactive dashboards and assistive care workflows. It demonstrates how multiple monitoring signals can support research into patient safety and caregiver assistance.

## Objectives

- Integrate physiological, ECG, mobility, pressure and platform telemetry in a unified interface.
- Demonstrate anomaly detection, activity recognition and experimental ECG classification.
- Support patient history, safety alerts, reports and assistive requests.
- Evaluate research models using documented datasets and experimental partitions.

## Application capabilities

| Workspace | Purpose |
|---|---|
| Overview | Unified monitoring dashboard |
| Patient management | Patient registration and management |
| Vital signs | Heart rate, SpO2 and temperature analysis |
| ECG | Recorded and synthetic waveform visualization |
| Mobility | Activity and movement classification |
| Platform monitoring | Pressure, occupancy and electrical telemetry |
| Safety centre | Internal safety alerts and resolution |
| Assistive care | Patient requests and caregiver workflow |
| Patient history | Historical monitoring records |
| Simulation studio | Simulated sensor inputs |
| AI research laboratory | Recorded dataset analysis and playback |
| Model performance | Experimental evaluation metrics |
| Decision analysis | Model interpretation and visualizations |
| Reports | PDF patient reports |
| Information | Platform and research information |
| Terms | Usage conditions and limitations |

## Assistive Care Platform

The assistive workspace demonstrates patient assistance requests, an internal SOS alert workflow and caregiver acknowledgement and resolution. Voice assistance and accessibility controls support interaction where browser capabilities permit. SOS events are internal demonstration alerts, not calls to emergency services. Voice functionality depends on browser and microphone permissions; public sessions are isolated and are not a production caregiver communication network.

## System architecture

```mermaid
flowchart TD
    A[Simulated sensors and manual inputs] --> B[Python backend]
    C[Recorded research datasets] --> D[Research preprocessing]
    D --> E[Research ML models]
    B --> F[Demonstration ML models]
    F --> G[Prediction and safety rules]
    G --> H[(SQLite session database)]
    I[Assistive requests and SOS] --> B
    B --> H
    E --> J[Research laboratory]
    H --> K[Interactive dashboard]
    J --> K
    K --> L[Charts and PDF reports]
```

## Technology stack

| Layer | Technology |
|---|---|
| Frontend | HTML5, CSS3, JavaScript, SVG |
| Backend | Python HTTP server |
| Database | SQLite |
| Machine learning | Scikit-learn, Joblib |
| Data and signal processing | NumPy, Pandas, SciPy, WFDB |
| Visualization | Matplotlib, SVG |
| Reports | ReportLab |
| Version control and deployment | Git, GitHub, Render |

## Machine learning models

| Module | Algorithm |
|---|---|
| Demonstration vital monitoring | Isolation Forest |
| Demonstration mobility monitoring | Random Forest |
| Recorded vital analysis | Isolation Forest |
| Recorded activity recognition | Linear SVM |
| Optimized offline ECG classification | Histogram Gradient Boosting |
| Automatic ECG beat classification | Hierarchical Gradient Boosting |

## Research datasets

| Dataset | Purpose |
|---|---|
| [BIDMC PPG and Respiration Dataset](https://physionet.org/content/bidmc/1.0.0/) | Physiological anomaly analysis |
| [UCI Human Activity Recognition](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) | Activity classification |
| [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) | ECG beat classification |

Selected recorded-data assets, trained research models and evaluation reports are bundled under `research_assets/`. Full original datasets are not bundled. See the attribution files in each dataset directory and comply with the original providers' licenses.

## Experimental model performance

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| UCI HAR Linear SVM | 95.49% | 95.53% |
| MIT-BIH baseline classifier | 84.16% | 32.14% |
| Optimized offline ECG classifier | 85.32% | 51.21% |
| Automatic ECG beat classifier | 73.66% | 41.00% |

These are retrospective experimental results, not clinical performance claims. ECG pipelines differ and are not directly comparable; repeated experiments reused the same retrospective test partition. The BIDMC detector was evaluated using statistical anomaly rates, not clinical accuracy, because adjudicated labels were unavailable. See [evaluation reports](research_assets/reports/).

## Application gallery

The following screenshots document earlier application workspaces. They may differ visually from the latest interface.

| Dashboard | Vital signs |
|---|---|
| ![Dashboard](screenshots/dashboard.png) | ![Vital signs](screenshots/vital-signs.png) |
| **ECG waveform** | **Mobility** |
| ![ECG](screenshots/ecg-waveform.png) | ![Mobility](screenshots/mobility.png) |
| **Patient management** | **Patient history** |
| ![Assistive Care](screenshots/assistive-care.png) | ![History](screenshots/patient-history.png) |
| **Platform monitoring** | **Decision analysis** |
| ![Platform](screenshots/platform-monitoring.png) | ![Decision](screenshots/decision-analysis.png) |

| ![AI Research Laboratory](screenshots/research-laboratory.png) | ![Safety Centre](screenshots/safety-centre.png) |
|---|---|

![Model performance](screenshots/model-performance.png)

## Project structure

```text
Wellspan-Health-Monitoring/
|-- backend/             # Server, database, research and assistive services
|-- frontend/            # Dashboard and charts
|-- datasets/            # Demonstration dataset partitions
|-- ml/                  # Training scripts and demonstration models
|-- research_assets/
|   |-- datasets/        # Selected recorded-data assets and attribution
|   |-- models/          # Trained research models
|   `-- reports/         # Experimental evaluation reports
|-- screenshots/         # Application screenshots
|-- tests/               # Automated tests
|-- requirements.txt
`-- README.md
```

## Installation and execution

Python 3.12 is the configured deployment version.

```bash
git clone https://github.com/DivyaSree-Mallu/Wellspan-Health-Monitoring.git
cd Wellspan-Health-Monitoring
python -m pip install -r requirements.txt
```

Windows CMD (local mode):

```cmd
set PUBLIC_DEMO=0
set HOST=127.0.0.1
set PORT=8001
python -m backend.server
```

Open http://127.0.0.1:8001. For local recorded-data research, download the original datasets and configure `WELLSPAN_DATA_DIR` to their parent directory as required by the research loader. Public demo mode is designed to use the bundled research assets.

## Automated testing

```bash
python -m unittest discover -s tests -v
```

Latest verified local result (commit `ad643c8`, 11 December 2026): **9 tests passed**, including assistive request lifecycle, SOS alerts, core workflow, recorded and synthetic ECG, migration preservation, simulation and dataset partition checks. These tests do not establish clinical validity or comprehensive browser coverage.

## Render deployment

| Setting | Value |
|---|---|
| Build command | `pip install -r requirements.txt` |
| Start command | `python -m backend.server` |
| HOST | `0.0.0.0` |
| PUBLIC_DEMO | `1` |
| PYTHON_VERSION | `3.12.10` |

The deployment was reported completed by the project team. Public-mode research support is included; individual live endpoint checks and repository connectivity after renaming should be verified separately.

## Security and privacy

Public demo mode uses isolated temporary session databases and session cookies. Input validation and environment-based configuration are included. Private database files are excluded from Git. Use fictional patient information only; this prototype is not a production health-record system.

## Limitations and future work

- No physical sensors are currently connected; simulated measurements are not patient readings.
- Statistical anomalies do not establish medical risk.
- ECG confidence scores are uncalibrated and rare beat classification needs improvement.
- Smartphone activity recognition does not establish wheelchair or fall detection performance.
- Independent clinical validation has not been performed.
- Future work includes hardware integration, independent evaluation, improved rare-class detection and authenticated caregiver communication.

## Disclaimer

Wellspan is an educational and academic research prototype, not a certified medical device. It must not be used for clinical diagnosis, treatment decisions or emergency monitoring.

---
**Wellspan-Health-Monitoring | Intelligent Monitoring. Patient Safety. Research Innovation.**

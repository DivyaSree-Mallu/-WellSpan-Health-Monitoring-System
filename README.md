# Wellspan-Health-Monitoring

### Intelligent Multi-Sensor Health Monitoring and Patient Safety Alert System

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Version](https://img.shields.io/badge/Version-5.3-green)
![Tests](https://img.shields.io/badge/Local%20Tests-7%20Passed-green)

## Project Overview

WellSpan is an intelligent software-based healthcare monitoring and patient safety research platform designed to integrate physiological monitoring, mobility analysis, ECG intelligence, pressure distribution analytics and automated safety alerts.

The system combines machine learning, recorded healthcare datasets, simulated sensor inputs and an interactive clinical dashboard to demonstrate assistive healthcare monitoring.

Developed as a B.Tech final-year major project.

## Live Application

- [Wellspan-Health-Monitoring Deployment](https://wellspan-5-3-final.onrender.com)
- [GitHub Repository](https://github.com/DivyaSree-Mallu/-WellSpan-Health-Monitoring-System)

Deployment verification is pending. The full recorded-data research laboratory currently operates locally.

## Key Features

- Clinical command centre
- Patient registration and management
- Heart rate, SpO₂ and temperature monitoring
- Intelligent vital-sign anomaly detection
- ECG waveform visualization
- Experimental cardiac beat classification
- Mobility and activity recognition
- Pressure distribution monitoring
- Platform occupancy and electrical telemetry
- Patient safety alerts and resolution
- Historical clinical analytics
- PDF patient reports
- Synthetic sensor simulation
- AI Research Laboratory
- Model evaluation and explainability
- Recorded dataset playback
- Research results export

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | HTML5, CSS3, JavaScript |
| Backend | Python HTTP Server |
| Database | SQLite |
| Machine Learning | Scikit-learn |
| Data Processing | NumPy, Pandas |
| Signal Processing | SciPy, WFDB |
| Visualization | Matplotlib, SVG |
| Report Generation | ReportLab |
| Model Storage | Joblib |
| Version Control | Git and GitHub |
| Deployment | Render |

## System Architecture

```mermaid
flowchart TD
    A[Simulated Sensors] --> D[Python Backend]
    B[Recorded Research Datasets] --> E[Data Preprocessing]
    C[Manual Inputs] --> D
    E --> F[Machine Learning Models]
    D --> F
    F --> G[Prediction and Analysis]
    G --> H[Safety Rules]
    G --> I[Research Laboratory]
    H --> J[SQLite Database]
    J --> K[Clinical Dashboard]
    I --> K
    K --> L[Reports and Visualization]
```

## Machine Learning Models

| Module | Algorithm |
|---|---|
| Demonstration vital monitoring | Isolation Forest |
| Demonstration mobility monitoring | Random Forest |
| Recorded vital analysis | Isolation Forest |
| Recorded activity recognition | Linear SVM |
| Offline ECG classification | Histogram Gradient Boosting |
| Automatic ECG beat classification | Hierarchical Gradient Boosting |

## Real-World Research Datasets

| Dataset | Research purpose |
|---|---|
| BIDMC PPG and Respiration Dataset | Physiological anomaly analysis |
| UCI Human Activity Recognition | Human movement classification |
| MIT-BIH Arrhythmia Database | ECG beat classification |

### Dataset Sources

- [BIDMC Dataset](https://physionet.org/content/bidmc/1.0.0/)
- [UCI Human Activity Recognition](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)

Dataset ownership remains with the respective providers. Users must comply with the applicable licenses and attribution requirements.

## Research Model Evaluation

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| UCI HAR Linear SVM | 95.49% | 95.53% |
| MIT-BIH baseline classifier | 84.16% | 32.14% |
| Optimized offline ECG classifier | 85.32% | 51.21% |
| Automatic ECG beat classifier | 73.66% | 41.00% |

The ECG results represent different experimental inference pipelines and are not directly comparable. Repeated ECG experiments used the same retrospective test partition and require independent external validation.

The BIDMC anomaly detector was evaluated using statistical anomaly rates rather than clinical accuracy because adjudicated anomaly labels were unavailable.

## Project Structure

```text
WellSpan/
├── backend/
│   ├── server.py
│   ├── database.py
│   ├── demo_session.py
│   ├── ecg.py
│   ├── migrations.py
│   ├── reports.py
│   ├── research.py
│   ├── research_cardiac.py
│   ├── simulation.py
│   └── schema.sql
├── frontend/
│   ├── index.html
│   └── charts/
├── datasets/
├── ml/
│   ├── saved_model/
│   ├── prepare_splits.py
│   ├── train_partitioned.py
│   └── train_ecg.py
├── research_assets/
│   ├── models/
│   └── reports/
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Local Execution

### Clone the repository

```bash
git clone -b Wellspan-Health-Monitoring-final https://github.com/DivyaSree-Mallu/-WellSpan-Health-Monitoring-System.git
cd -WellSpan-Health-Monitoring-System
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Start the application on Windows

```cmd
set PUBLIC_DEMO=0
set HOST=127.0.0.1
set PORT=8001
python -m backend.server
```

Open http://127.0.0.1:8001 in your browser.

### Configure research datasets

Download and extract the three research datasets from their official sources.

Set `WELLSPAN_DATA_DIR` to the directory containing the extracted datasets.

The trained research models and evaluation reports are included in the release branch. Full raw research datasets are not bundled.

## Testing

```bash
python -m unittest discover -s tests -v
```

Verified local results:

- Backend unit tests: 7 passed
- Backend unit test errors: 0
- Research endpoint smoke checks: 4 passed

## Render Deployment

Build command:

```bash
pip install -r requirements.txt
```

Start command:

```bash
python -m backend.server
```

Environment variables:

| Variable | Value |
|---|---|
| HOST | 0.0.0.0 |
| PUBLIC_DEMO | 1 |
| PYTHON_VERSION | 3.12.10 |

The Python version above is the existing Render configuration. Compatibility with the updated release requires deployment testing.

Public demo mode uses isolated temporary session databases. Recorded-data research endpoints remain restricted to local execution.

## Security and Privacy

- Isolated public demonstration sessions
- Secure session cookies
- Temporary session databases
- Input validation
- Environment-based configuration
- Private database files excluded from Git

Only fictional patient information should be entered into the demonstration platform.

## Research Limitations

- No physical sensors are currently connected.
- Simulated measurements are not real patient readings.
- Statistical anomaly detection does not establish medical risk.
- ECG predictions are experimental and confidence scores are uncalibrated.
- Rare cardiac beat classification requires further improvement.
- Smartphone activity recognition does not establish wheelchair or fall detection performance.
- Independent clinical validation has not been performed.

## Disclaimer

WellSpan is an educational and academic research prototype. It is not a certified medical device and must not be used for clinical diagnosis, treatment decisions or emergency monitoring.

---

**Wellspan-Health-Monitoring — Intelligent Monitoring. Patient Safety. Research Innovation.**




<h1 align="center">🩺 WellSpan</h1>



<h3 align="center">Intelligent Multi-Sensor Health Monitoring and Patient Safety Alert System</h3>



<p align="center">

&#x20; <img src="https://img.shields.io/badge/Python-3.11%2B-blue?logo=python" alt="Python">

&#x20; <img src="https://img.shields.io/badge/Machine-Learning-orange" alt="Machine Learning">

&#x20; <img src="https://img.shields.io/badge/Database-SQLite-blue?logo=sqlite" alt="SQLite">

&#x20; <img src="https://img.shields.io/badge/JavaScript-Frontend-yellow?logo=javascript" alt="JavaScript">

&#x20; <img src="https://img.shields.io/badge/Status-Research\_Prototype-green" alt="Status">

</p>



<p align="center">

&#x20; <strong>An intelligent assistive healthcare research platform powered by Machine Learning.</strong>

</p>



\---



\## 📌 Project Overview



WellSpan is an intelligent multi-sensor health monitoring and patient safety alert system designed to analyze vital signs, mobility patterns and patient safety parameters.



The system integrates Machine Learning algorithms, interactive dashboards, ECG waveform visualization and patient-specific data management into a unified healthcare research platform.



This project is developed as an academic research prototype using fictional patient data and simulated sensor inputs.



\## 🎯 Project Objectives



\- Monitor patient vital signs.

\- Detect abnormal health patterns using Machine Learning.

\- Classify mobility and activity patterns.

\- Identify potential patient safety concerns.

\- Visualize ECG waveforms.

\- Maintain patient-specific monitoring history.

\- Provide understandable health status guidance.



\## ✨ Key Features



| Feature | Description |

|---|---|

| Vital Signs Monitoring | Heart rate, SpO2 and temperature analysis |

| Anomaly Detection | Isolation Forest-based abnormal pattern detection |

| Mobility Classification | Random Forest-based activity classification |

| Patient Management | Patient-specific records and monitoring history |

| ECG Visualization | MIT-BIH research waveform visualization |

| Safety Monitoring | Prototype pressure and electrical safety alerts |

| CSV Analysis | Batch processing of mobility sensor data |

| Interactive Dashboard | Responsive interface and performance charts |



\## 🛠️ Technology Stack



| Category | Technologies |

|---|---|

| Frontend | HTML5, CSS3, JavaScript |

| Backend | Python Standard Library HTTP Server |

| Machine Learning | Scikit-learn |

| Algorithms | Isolation Forest, Random Forest |

| Database | SQLite |

| Data Processing | NumPy, Pandas |

| Visualization | Matplotlib |

| Model Storage | Joblib |

| ECG Processing | WFDB |

| Version Control | Git and GitHub |



\## 🏗️ System Architecture



```mermaid

flowchart TD

&#x20;   A\[Simulated Sensor Inputs] --> B\[WellSpan Dashboard]

&#x20;   B --> C\[Python HTTP API]

&#x20;   C --> D\[Data Processing]

&#x20;   D --> E\[Isolation Forest]

&#x20;   D --> F\[Random Forest]

&#x20;   D --> G\[Safety Rules]

&#x20;   D --> H\[ECG Waveform Processing]

&#x20;   E --> I\[Analysis Results]

&#x20;   F --> I

&#x20;   G --> I

&#x20;   H --> I

&#x20;   I --> J\[SQLite Database]

&#x20;   I --> K\[Patient Monitoring Dashboard]

```



\## 🤖 Machine Learning Models



\### 1. Isolation Forest



Used to identify unusual patterns in patient vital signs.



Input parameters:



\- Heart Rate

\- Blood Oxygen Saturation (SpO2)

\- Body Temperature



\### 2. Random Forest Classifier



Used to classify patient mobility patterns based on accelerometer and gyroscope features.



The original synthetic-data evaluation reported a mobility classification accuracy of \*\*98.44%\*\*. This is not a measure of clinical accuracy.





<h2>📸 Application Screenshots</h2>



<h3>1. Main Dashboard</h3>

<img src="screenshots/dashboard.png" width="100%">



<h3>2. Vital Signs Prediction</h3>

<img src="screenshots/vital-signs.png" width="100%">



<h3>3. Mobility Prediction</h3>

<img src="screenshots/mobility.png" width="100%">



<h3>4. Model Performance</h3>

<img src="screenshots/model-performance.png" width="100%">



<h3>5. Decision Analysis</h3>

<img src="screenshots/decision-analysis.png" width="100%">



<h3>6. Patient Management</h3>

<img src="screenshots/patient-management.png" width="100%">



<h3>7. ECG Waveform Visualization</h3>

<img src="screenshots/ecg-waveform.png" width="100%">



<h3>8. Platform Monitoring</h3>

<img src="screenshots/platform-monitoring.png" width="100%">



<h3>9. Patient History</h3>

<img src="screenshots/patient-history.png" width="100%">



<hr>



\## 📊 Model Performance



\### Confusion Matrix



!\[Confusion Matrix](frontend/charts/matrix.png)



\### ROC Curve



!\[ROC Curve](frontend/charts/roc.png)



\### Precision-Recall Curve



!\[Precision Recall](frontend/charts/pr.png)



\### Feature Importance



!\[Feature Importance](frontend/charts/importance.png)



\### Decision Interpretation



!\[Decision Interpretation](frontend/charts/decision.png)



\### Vital Signs Analysis



!\[Vital Signs Analysis](frontend/charts/vital.png)



\## 📂 Project Structure



```text

WellSpan/

├── backend/

│   ├── server.py

│   └── schema.sql

├── frontend/

│   ├── index.html

│   └── charts/

├── datasets/

├── ml/

│   ├── saved\_model/

│   ├── train\_models.py

│   ├── train\_vitals\_model.py

│   ├── train\_mobility\_model.py

│   ├── build\_charts.py

│   └── inspect\_ecg.py

├── legacy/

├── tests/

├── .env.example

├── .gitignore

├── requirements.txt

├── setup.bat

├── run.bat

├── TEST\_REPORT.txt

└── README.md

```



\## 🚀 Installation and Setup



\### Prerequisites



\- Python 3.11 - 3.13

\- Git

\- Web Browser



\### Step 1: Clone the Repository



```bash

git clone https://github.com/DivyaSree-Mallu/-WellSpan-Health-Monitoring-System.git

cd -WellSpan-Health-Monitoring-System

```



\### Step 2: Create a Virtual Environment



```bash

python -m venv venv

```



\### Step 3: Activate the Environment (Windows)



```cmd

venv\\Scripts\\activate

```



\### Step 4: Install Dependencies



```bash

python -m pip install -r requirements.txt

```



\### Step 5: Run the Application



```bash

python -m backend.server

```



\### Step 6: Open the Dashboard



Open the following URL in your browser:



http://127.0.0.1:8000



Alternatively, Windows users can execute `setup.bat` followed by `run.bat`.



\## 🫀 ECG Dataset



The ECG visualization module uses the MIT-BIH Arrhythmia Database.



Dataset source:



https://physionet.org/content/mitdb/1.0.0/



Download and extract the dataset into the project directory using the folder name:



`mit-bih-arrhythmia-database-1.0.0`



The dataset is excluded from GitHub to reduce repository size.



The ECG module supports waveform visualization. A trained ECG classifier is not currently included.



\## 🔗 API Endpoints



| Method | Endpoint | Purpose |

|---|---|---|

| GET | /api/patients | Retrieve patients |

| POST | /api/patients | Create patient |

| GET | /api/history?patient\_id=ID | Patient history |

| POST | /api/analyze/vitals | Analyze vital signs |

| POST | /api/analyze/mobility | Classify mobility |

| POST | /api/analyze/platform | Platform safety analysis |

| POST | /api/ack | Acknowledge alerts |

| POST | /api/csv | Batch CSV analysis |

| GET | /api/ecg?record=100 | Load ECG waveform |



\## 🧪 Testing



Run the automated tests using:



```bash

python -m unittest discover -s tests -v

```



Refer to `TEST\_REPORT.txt` for previously recorded test results and limitations.



\## 👥 Project Team



This project is developed collaboratively by a four-member academic project team.



Team member details and individual GitHub profiles will be added after contributor setup.



\## 🔮 Future Enhancements



\- Real-time IoT sensor integration.

\- Secure authentication and role-based access.

\- Remote patient monitoring.

\- Mobile application integration.

\- ECG classification model development.

\- Secure cloud deployment.

\- Clinical evaluation and validation.



\## ⚠️ Disclaimer



WellSpan is an academic research prototype intended for educational and demonstration purposes only.



\- Use fictional patient information only.

\- No connected medical hardware is currently supported.

\- The application is not clinically validated.

\- Predictions are not medical diagnoses.

\- Synthetic-data accuracy does not represent clinical performance.

\- The login-free application is intended for localhost use only.

\- Do not expose the current application publicly.



\---





\### WellSpan



\*\*Intelligent Monitoring | Patient Safety | Assistive Healthcare\*\*



Developed for Academic Research and Innovation.



⭐ Star this repository if you find the project useful.








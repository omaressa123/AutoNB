<div align="center">

# AutoNB — Automatic Notebook Builder

**Turn raw datasets into pre-executed, publication-ready Jupyter notebooks — automatically.**

[![Status](https://img.shields.io/badge/Status-Finished-success?style=for-the-badge)](https://github.com/omaressa123/AutoNB)
[![Version](https://img.shields.io/badge/Version-1.0-blue?style=for-the-badge)](https://github.com/omaressa123/AutoNB/releases)
[![License](https://img.shields.io/badge/License-Open%20Source-green?style=for-the-badge)](https://github.com/omaressa123/AutoNB)
[![⬇️ Download v1.0](https://img.shields.io/badge/Download-v1.0-2563eb?style=for-the-badge&logo=github&logoColor=white)](https://github.com/omaressa123/AutoNB/archive/refs/heads/main.zip)

[Live Demo](#-quick-start) · [Documentation](#-documentation) · [Report Bug](https://github.com/omaressa123/AutoNB/issues)

</div>

---

## About

**AutoNB v1.0** is a **finished**, fully open-source data science engine. Upload a CSV, Excel, or JSON file and receive a complete `.ipynb` notebook with cleaning, exploratory analysis, machine learning, SHAP explainability, and styled outputs — already executed and ready to share.

> **Open Source & Free** — Anyone can download, clone, run locally, or deploy with Docker. No API keys, no paywall, no signup required.

---

## Built With

The stack below reflects every major dependency used in this project:

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/Redis-DC382D?style=for-the-badge&logo=redis&logoColor=white" alt="Redis" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/XGBoost-337AB7?style=for-the-badge" alt="XGBoost" />
  <img src="https://img.shields.io/badge/Statsmodels-4B8BBE?style=for-the-badge" alt="Statsmodels" />
  <img src="https://img.shields.io/badge/SHAP-Explainability-8B5CF6?style=for-the-badge" alt="SHAP" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge" alt="Seaborn" />
</p>

| Technology | Role in AutoNB |
|---|---|
| **Python 3.10+** | Core runtime for the pipeline and notebook execution |
| **FastAPI + Uvicorn** | REST API and web server |
| **Redis** | Session storage (with in-memory fallback if unavailable) |
| **Pandas / NumPy** | Data loading, transformation, and numerical work |
| **scikit-learn / XGBoost** | AutoML model competition and cross-validation |
| **Statsmodels** | Time-series forecasting (ARIMA) |
| **SHAP** | Scientific model explainability (beeswarm & importance plots) |
| **nbformat / nbconvert / IPykernel** | Notebook building and background execution |
| **Docker** | Containerized deployment (backend, Redis, sandbox) |
| **Vanilla JavaScript** | Zero-dependency single-page upload UI |

---

## Table of Contents

- [Key Features](#-key-features)
- [Pipeline Phases (Screenshots)](#-pipeline-phases-screenshots)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
  - [Option 1 — Local (Python)](#option-1--local-python)
  - [Option 2 — Docker (Recommended)](#option-2--docker-recommended)
- [Usage](#-usage)
- [Sample Datasets](#-sample-datasets)
- [Docker Details](#-docker-details)
- [API Endpoints](#-api-endpoints)
- [Documentation](#-documentation)
- [Download](#-download)

---

## ✨ Key Features

- **One-Click Generation** — Upload data, download a complete `.ipynb` file. No coding required.
- **Intelligent Auto-Modeling** — Automatically detects and runs the best analysis path:
  - **Regression** — XGBoost with R², MAE, and RMSE
  - **Classification** — Random Forest & XGBoost with ROC-AUC and classification reports
  - **Unsupervised** — K-Means clustering + PCA + Elbow method
  - **NLP** — Naive Bayes with predictive word analysis
  - **Time Series** — ARIMA forecasting with ACF/PACF diagnostics
- **SHAP Explainability** — Beeswarm summary plots and global importance bars for supervised models
- **Advanced Cleaning** — KNN imputation, MICE, removal of null/constant columns
- **Pre-Executed Notebooks** — All cells run before download; open and read immediately
- **Data Quality Audit** — Mathematical scoring: \( Q = 0.40C + 0.20U + 0.20F + 0.20P \)

---

## 📸 Pipeline Phases (Screenshots)

Each screenshot below maps to a stage of the AutoNB workflow — from upload to finished notebook.

<p align="center">
  <b>Phase 1 — Upload Interface</b><br/>
  <img src="1.png" width="45%" alt="Phase 1: Upload your dataset" />
</p>

<p align="center">
  <b>Phase 2 — Data Ingestion & Quality Audit</b><br/>
  <img src="2.png" width="45%" alt="Phase 2: Ingestion and audit" />
</p>

<p align="center">
  <b>Phase 3 — Cleaning & Exploratory Analysis</b><br/>
  <img src="3.png" width="45%" alt="Phase 3: Cleaning and EDA" />
</p>

<p align="center">
  <b>Phase 4 — AutoML Modeling & SHAP</b><br/>
  <img src="4.png" width="45%" alt="Phase 4: Modeling and SHAP" />
</p>

<p align="center">
  <b>Phase 5 — Pre-Executed Notebook Output</b><br/>
  <img src="5.png" width="45%" alt="Phase 5: Finished notebook download" />
</p>

---

## 🏗️ Architecture

AutoNB follows a modular pipeline orchestrated by a single FastAPI backend:

```
Upload → Ingestor → Auditor → Cleaner → Explorer → Modeler → Assembler → Download
```

```mermaid
graph LR
    A[📁 Upload] --> B[Ingestor]
    B --> C[Auditor]
    C --> D[Cleaner]
    D --> E[Explorer]
    E --> F[Modeler]
    F --> G[Assembler]
    G --> H[📓 .ipynb Download]
```

For the full system diagram including AutoML competition logic and SHAP layer, see [system_diagram.md](./system_diagram.md).

---

## 📁 Project Structure

```
AutoNB/
├── index.html                  # Single-page frontend (upload UI)
├── docker-compose.yml          # Multi-service Docker orchestration
├── README.md                   # This file
├── system_diagram.md           # Detailed architecture diagram
├── troubleshooting.md          # Development notes & bug resolutions
│
├── backend/
│   ├── main.py                 # FastAPI entry point & API routes
│   ├── orchestrator.py         # Pipeline coordinator (Ingest → Assemble)
│   ├── utils.py                # MockRedis fallback for local dev
│   ├── requirements.txt        # Python dependencies
│   ├── Dockerfile              # Backend container image
│   │
│   ├── modules/
│   │   ├── ingestor.py         # Multi-format parsing (.csv, .xlsx, .json)
│   │   ├── auditor.py          # Data quality scoring
│   │   ├── cleaner.py          # KNN / MICE imputation
│   │   ├── explorer.py         # EDA, skewness, visualizations
│   │   ├── modeler.py          # AutoML selection + SHAP
│   │   └── assembler.py        # Notebook build & nbconvert execution
│   │
│   └── sandbox/
│       └── Dockerfile          # Isolated execution environment (no network)
│
└── data_test/                  # Sample datasets for testing
    ├── HR-Employee-Attrition.csv
    ├── Breast_cancer_dataset.csv
    ├── home_surveillance_ecommerce_2026.csv
    ├── AI_Workflow_Optimization_Dataset_2500_Rows_v1.csv
    └── llm_hallucination_dataset_v1.csv
```

---

## 🚀 Installation

### Prerequisites

- **Python 3.10+** (for local setup)
- **Docker & Docker Compose** (for containerized setup)
- **Git** (to clone the repository)

### Option 1 — Local (Python)

```powershell
# 1. Clone the repository
git clone https://github.com/omaressa123/AutoNB.git
cd AutoNB

# 2. Create a virtual environment (recommended)
python -m venv venv
.\venv\Scripts\Activate.ps1        # Windows
# source venv/bin/activate         # macOS / Linux

# 3. Install dependencies
pip install -r backend/requirements.txt

# 4. Start the server
python backend/main.py
```

Open **http://localhost:8000** in your browser.

> **Note:** Redis is optional. If Redis is not running, AutoNB automatically falls back to an in-memory session store (`MockRedis`).

### Option 2 — Docker (Recommended)

```bash
# Clone and enter the project
git clone https://github.com/omaressa123/AutoNB.git
cd AutoNB

# Build and start all services
docker-compose up --build
```

Open **http://localhost:8000** in your browser.

To stop:

```bash
docker-compose down
```

---

## 📖 Usage

1. Open **http://localhost:8000**
2. Drag & drop or select a dataset (`.csv`, `.xlsx`, or `.json`)
3. Wait for the pipeline to complete (ingest → audit → clean → explore → model → assemble)
4. Click **Download** to save `AutoNB_Analysis.ipynb`
5. Open the notebook in Jupyter Lab, VS Code, or Google Colab — all outputs are already rendered

---

## 🧪 Sample Datasets

The `data_test/` folder includes ready-to-use datasets covering different ML task types:

| File | Suggested Task |
|---|---|
| `HR-Employee-Attrition.csv` | Classification |
| `Breast_cancer_dataset.csv` | Classification |
| `home_surveillance_ecommerce_2026.csv` | Regression / EDA |
| `AI_Workflow_Optimization_Dataset_2500_Rows_v1.csv` | Regression |
| `llm_hallucination_dataset_v1.csv` | NLP / Classification |

---

## 🐳 Docker Details

AutoNB ships with **two Dockerfiles** and a **docker-compose** stack:

### `backend/Dockerfile`

| Setting | Value |
|---|---|
| Base image | `python:3.10-slim` |
| Installs | All packages from `backend/requirements.txt` |
| Exposes | Port `8000` |
| Command | `uvicorn main:app --host 0.0.0.0 --port 8000` |

### `backend/sandbox/Dockerfile`

| Setting | Value |
|---|---|
| Base image | `python:3.10-slim` |
| Purpose | Isolated data-processing environment |
| Libraries | pandas, numpy, matplotlib, seaborn, scikit-learn, scipy, joblib |
| Network | **Disabled** (`network_mode: none`) for security |

### `docker-compose.yml` — Services

| Service | Image | Port | Description |
|---|---|---|---|
| `backend` | Built from `backend/Dockerfile` | `8000` | FastAPI application server |
| `redis` | `redis:7-alpine` | `6379` | Session persistence |
| `sandbox` | Built from `backend/sandbox/Dockerfile` | — | Sandboxed execution container |

Shared volume: `./temp_uploads` is mounted into both `backend` and `sandbox` for file handoff.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/session/upload` | Upload a dataset and run the full pipeline |
| `GET` | `/api/session/{id}/notebook` | Retrieve notebook JSON |
| `GET` | `/api/session/{id}/download` | Download the `.ipynb` file |
| `DELETE` | `/api/session/{id}` | Purge session data |

---

## 📄 Documentation

| Document | Description |
|---|---|
| [system_diagram.md](./system_diagram.md) | Full architecture & module descriptions |
| [troubleshooting.md](./troubleshooting.md) | Known issues and resolutions during development |

---

## ⬇️ Download

**AutoNB v1.0** is complete and available as open source. Choose any option below:

<p align="center">
  <a href="https://github.com/omaressa123/AutoNB/archive/refs/heads/main.zip">
    <img src="https://img.shields.io/badge/⬇️_Download-ZIP_(v1.0)-2563eb?style=for-the-badge&logo=github&logoColor=white" alt="Download ZIP v1.0" />
  </a>
  &nbsp;
  <a href="https://github.com/omaressa123/AutoNB">
    <img src="https://img.shields.io/badge/View_on-GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="View on GitHub" />
  </a>
</p>

```bash
# Or clone with Git
git clone https://github.com/omaressa123/AutoNB.git
```

---

<div align="center">

**AutoNB v1.0** — Finished · Open Source · Free to use

Made with ❤️ for instant, explainable data science

</div>

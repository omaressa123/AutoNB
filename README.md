# AutoNB: Automatic Notebook Builder 🚀

AutoNB is a fully autonomous data science engine that converts raw datasets into professional, pre-executed, and beautifully styled Jupyter notebooks. Upload your data, and AutoNB intelligently handles everything from cleaning to advanced machine learning modeling.

## ✨ Key Features

- **One-Click Generation**: No configuration or coding required. Just upload and download.
- **Intelligent Auto-Modeling**: Automatically detects and implements the best path based on your data:
  - **Regression**: Linear → Ridge/Lasso → XGBoost.
  - **Classification**: Logistic Regression → Random Forest / XGBoost.
  - **Unsupervised**: K-Means Clustering + PCA.
  - **NLP**: Naive Bayes classification for text data.
  - **Time Series**: ARIMA forecasting and diagnostics.
- **Pre-Executed Results**: Downloaded notebooks contain all outputs, charts, and metrics—no need to "Run All".
- **Visual Reports**: Professionally styled with color-coded section headers for readability.
- **Data Quality Audit**: Automatic mathematical scoring ($Q = 0.40C + 0.20U + 0.20F + 0.20P$).

## 🏗️ Architecture

- **Frontend**: Single-page vanilla JavaScript application (no frameworks, zero dependencies).
- **Backend**: FastAPI (Python) managing a modular processing pipeline.
- **Modules**:
  - `Ingestor`: Multi-format parsing (.csv, .xlsx, .json).
  - `Auditor`: Statistical quality checking.
  - `Cleaner`: Heuristic-based automated cleaning.
  - `Explorer`: Advanced EDA with skewness/kurtosis and multi-variate analysis.
  - `Modeler`: Rule-based ML selection logic.
  - `Assembler`: Notebook compilation and background execution.

## 🚀 Quick Start

### 1. Local Setup
```powershell
# Clone the repository
git clone https://github.com/omaressa123/AutoNB.git
cd AutoNB

# Install dependencies
pip install -r backend/requirements.txt

# Start the server
python backend/main.py
```
Open `http://localhost:8000` in your browser.

### 2. Docker Setup
```bash
docker-compose up --build
```

## 🛠️ Requirements
- Python 3.10+
- Pandas, NumPy, Scikit-Learn, XGBoost, Statsmodels
- Nbconvert, IPykernel (for notebook execution)

## 📄 Documentation
For details on specific bugs encountered during development and their resolutions, see [troubleshooting.md](./troubleshooting.md).

---
Developed as an autonomous tool for instant data analysis.

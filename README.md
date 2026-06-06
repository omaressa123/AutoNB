# AutoNB: Automatic Notebook Builder 

AutoNB is a fully autonomous data science engine that converts raw datasets into professional, pre-executed, and beautifully styled Jupyter notebooks. Upload your data, and AutoNB intelligently handles everything from cleaning to advanced machine learning modeling with scientific explainability.

## 📸 Visual Showcase

<p align="center">
  <img src="1.png" width="45%" />
  <img src="2.png" width="45%" />
</p>
<p align="center">
  <img src="3.png" width="45%" />
  <img src="4.png" width="45%" />
  <img src="5.png" width="45%" />
</p>

## ✨ Key Features

- **One-Click Generation**: Zero-code interface. Upload data and download a complete `.ipynb` file.
- **Intelligent Auto-Modeling**: Automatically detects and implements the best path:
  - **Regression**: XGBoost with R², MAE, and RMSE metrics.
  - **Classification**: Random Forest and XGBoost with ROC-AUC and detailed reports.
  - **Unsupervised**: K-Means Clustering + PCA + Elbow Method.
  - **NLP**: Naive Bayes classification with predictive word analysis.
  - **Time Series**: ARIMA forecasting with ACF/PACF diagnostics.
- **Scientific Explainability (SHAP)**: 
  - Integrated **SHAP (Shapley Additive Explanations)** for all supervised models.
  - Generates summary plots (beeswarm) and global importance bars for "paper-ready" analysis.
- **Advanced Data Cleaning**: 
  - Robust handling of missing values using **KNN Imputation** and **MICE (Multivariate Imputation by Chained Equations)**.
  - Automatic removal of all-null columns and constant features.
- **Pre-Executed Results**: Downloaded notebooks contain all outputs, charts, and metrics—no need to "Run All".
- **Visual Reports**: Professionally styled with color-coded section headers for readability.
- **Data Quality Audit**: Automatic mathematical scoring ($Q = 0.40C + 0.20U + 0.20F + 0.20P$).

## 🏗️ Architecture

- **Frontend**: Single-page vanilla JavaScript application (no frameworks, zero dependencies).
- **Backend**: FastAPI (Python) managing a modular processing pipeline.
- **Modules**:
  - `Ingestor`: Multi-format parsing (.csv, .xlsx, .json).
  - `Auditor`: Statistical quality checking and scoring.
  - `Cleaner`: Advanced mathematical imputation (KNN, MICE).
  - `Explorer`: Advanced EDA with skewness/kurtosis and multi-variate analysis.
  - `Modeler`: Rule-based ML selection with SHAP explainability.
  - `Assembler`: Notebook compilation and background execution via `nbconvert`.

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

import os
import pandas as pd
import numpy as np
from typing import List, Dict, Any

class Modeler:
    def __init__(self):
        pass

    async def process(self, df: pd.DataFrame, session_id: str) -> List[Dict[str, Any]]:
        is_time_series = self._detect_time_series(df)
        has_text = self._detect_text_data(df)
        target_col = df.columns[-1]
        
        if is_time_series:
            return self._generate_time_series_cells(df)
        if has_text:
            return self._generate_text_cells(df, target_col)
        if self._is_continuous(df[target_col]):
            return self._generate_regression_cells(target_col)
        if self._is_binary(df[target_col]):
            return self._generate_binary_classification_cells(target_col)
        if self._is_multiclass(df[target_col]):
            return self._generate_multiclass_cells(target_col)
        return self._generate_unsupervised_cells()

    def _detect_time_series(self, df):
        for col in df.columns:
            if 'date' in col.lower() or 'time' in col.lower() or pd.api.types.is_datetime64_any_dtype(df[col]):
                return True
        return False

    def _detect_text_data(self, df):
        for col in df.select_dtypes(include=['object']).columns:
            if df[col].str.len().mean() > 50:
                return True
        return False

    def _is_continuous(self, series):
        return np.issubdtype(series.dtype, np.number) and series.nunique() > 20

    def _is_binary(self, series):
        return series.nunique() == 2

    def _is_multiclass(self, series):
        return 2 < series.nunique() <= 20 or series.dtype == 'object'

    def _header(self, title, color, text):
        return {
            "type": "markdown",
            "source": f"<div style='padding:15px; background-color:{color}10; border-radius:10px; border-left:5px solid {color};'>"
                      f"<h2>{title}</h2>"
                      f"{text}"
                      f"</div>"
        }

    def _generate_regression_cells(self, target):
        return [
            self._header("§ 7 Advanced Model Training: Regression", "#673ab7", f"Predicting continuous target: <b>{target}</b>"),
            {
                "type": "markdown",
                "source": "### **Advanced Regression Analysis**\n"
                          "Using **XGBoost** with automated feature importance and error analysis."
            },
            {
                "type": "code",
                "source": f"""from xgboost import XGBRegressor, plot_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib

# 1. Feature Engineering
X = pd.get_dummies(df.drop(columns=['{target}']), drop_first=True)
y = df['{target}']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Advanced Training
model = XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=6, n_jobs=-1)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

# 3. Comprehensive Evaluation
y_pred = model.predict(X_test)
print(f"--- Model Metrics ---")
print(f"R² Score: {{r2_score(y_test, y_pred):.4f}}")
print(f"MAE: {{mean_absolute_error(y_test, y_pred):.4f}}")
print(f"RMSE: {{np.sqrt(mean_squared_error(y_test, y_pred)):.4f}}")

# 4. Feature Importance
plt.figure(figsize=(10, 8))
plot_importance(model, max_num_features=10)
plt.title('Top 10 Most Influential Features')
plt.show()

# 5. Residual Analysis
residuals = y_test - y_pred
plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_pred, y=residuals)
plt.axhline(0, color='red', linestyle='--')
plt.title('Residual Plot (Error Distribution)')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.show()

joblib.dump(model, 'model.joblib')"""
            }
        ]

    def _generate_binary_classification_cells(self, target):
        return [
            self._header("§ 7 Advanced Model Training: Binary Classification", "#3f51b5", f"Predicting binary target: <b>{target}</b>"),
            {
                "type": "markdown",
                "source": "### **Advanced Classification Analysis**\n"
                          "Using **Random Forest** with detailed performance metrics and ROC analysis."
            },
            {
                "type": "code",
                "source": f"""from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay
import joblib

# 1. Preparation
X = pd.get_dummies(df.drop(columns=['{target}']), drop_first=True)
y = df['{target}']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Training
model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 3. Evaluation
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print(f"Accuracy: {{accuracy_score(y_test, y_pred):.4f}}")
print(f"ROC-AUC: {{roc_auc_score(y_test, y_prob):.4f}}")
print("\\nClassification Report:\\n", classification_report(y_test, y_pred))

# 4. Visualizations
fig, ax = plt.subplots(1, 2, figsize=(16, 6))

# Confusion Matrix
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues', ax=ax[0])
ax[0].set_title('Confusion Matrix')

# ROC Curve
RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax[1])
ax[1].set_title('ROC Curve')
plt.show()

joblib.dump(model, 'model.joblib')"""
            }
        ]

    def _generate_multiclass_cells(self, target):
        return [
            self._header("§ 7 Advanced Model Training: Multi-class", "#009688", f"Predicting multi-category target: <b>{target}</b>"),
            {
                "type": "code",
                "source": f"""from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

le = LabelEncoder()
y = le.fit_transform(df['{target}'])
X = pd.get_dummies(df.drop(columns=['{target}']), drop_first=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = XGBClassifier(n_estimators=200, use_label_encoder=False, eval_metric='mlogloss')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Multi-class Accuracy: {{accuracy_score(y_test, y_pred):.4f}}")
print("\\nDetailed Report:\\n", classification_report(y_test, y_pred))

plt.figure(figsize=(10, 8))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, cmap='Greens')
plt.title('Multi-class Confusion Matrix')
plt.show()

joblib.dump(model, 'model.joblib')"""
            }
        ]

    def _generate_unsupervised_cells(self):
        return [
            self._header("§ 7 Advanced Unsupervised Learning", "#607d8b", "Structure discovery via <b>K-Means + PCA + Elbow Method</b>"),
            {
                "type": "code",
                "source": """from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

X = df.select_dtypes(include=[np.number]).fillna(0)
X_scaled = StandardScaler().fit_transform(X)

# 1. Elbow Method to find optimal K
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init='auto')
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(10, 5))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
plt.title('Elbow Method (Optimal K Discovery)')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()

# 2. PCA Visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
clusters = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis', edgecolor='k', alpha=0.7)
plt.colorbar(label='Cluster ID')
plt.title('Clusters visualized with PCA Components', fontsize=14)
plt.show()"""
            }
        ]

    def _generate_text_cells(self, df, target):
        return [
            self._header("§ 7 NLP: Advanced Text Classification", "#795548", f"Analyzing text data to predict: <b>{target}</b>"),
            {
                "type": "code",
                "source": f"""from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

text_col = [col for col in df.columns if df[col].dtype == 'object'][0]
X, y = df[text_col], df['{target}']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

text_clf = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1,2))), 
    ('clf', MultinomialNB(alpha=0.1))
])
text_clf.fit(X_train, y_train)

y_pred = text_clf.predict(X_test)
print(f"Text Accuracy: {{text_clf.score(X_test, y_test):.4f}}")
print("\\nNLP Performance Report:\\n", classification_report(y_test, y_pred))"""
            }
        ]

    def _generate_time_series_cells(self, df):
        return [
            self._header("§ 7 Advanced Time Series Analysis", "#e91e63", "Temporal forecasting using <b>ARIMA & Diagnostics</b>"),
            {
                "type": "code",
                "source": """from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

y = df.select_dtypes(include=[np.number]).iloc[:, -1]

# 1. ACF/PACF Diagnostics
fig, ax = plt.subplots(1, 2, figsize=(16, 4))
plot_acf(y, ax=ax[0])
plot_pacf(y, ax=ax[1])
plt.show()

# 2. ARIMA Model
model = ARIMA(y, order=(1,1,1))
model_fit = model.fit()
print(model_fit.summary())

# 3. Forecast Next 10 Steps
forecast = model_fit.forecast(steps=10)
plt.figure(figsize=(10, 6))
plt.plot(y.tail(50), label='Historical')
plt.plot(range(len(y), len(y)+10), forecast, label='Forecast', color='red')
plt.title('Time Series Forecast (Next 10 Periods)')
plt.legend()
plt.show()"""
            }
        ]

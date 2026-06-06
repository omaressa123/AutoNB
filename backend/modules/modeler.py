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
        
        # Add a scientific context section for supervised learning
        interpretability_intro = []
        if not is_time_series and not self._is_unsupervised(df):
            interpretability_intro = [
                self._header("Model Interpretability Framework", "#2196f3", "Integrating SHAP (Shapley Additive Explanations) for scientific rigor."),
                {
                    "type": "markdown",
                    "source": "### **Why Interpretability Matters?**\n"
                              "In modern data science and research papers, understanding **why** a model makes a prediction is as important as the prediction itself. "
                              "We use **SHAP values**, a game-theoretic approach to explain the output of any machine learning model. "
                              "It connects optimal credit allocation with local explanations using the classical Shapley values from game theory and their related extensions."
                }
            ]

        if is_time_series:
            return self._generate_time_series_cells(df)
        if has_text:
            return interpretability_intro + self._generate_text_cells(df, target_col)
        if self._is_continuous(df[target_col]):
            return interpretability_intro + self._generate_regression_cells(target_col)
        if self._is_binary(df[target_col]):
            return interpretability_intro + self._generate_binary_classification_cells(target_col)
        if self._is_multiclass(df[target_col]):
            return interpretability_intro + self._generate_multiclass_cells(target_col)
        return self._generate_unsupervised_cells()

    def _is_unsupervised(self, df):
        # Basic heuristic: if we don't have a clear target or user didn't specify, but here we assume last col is target
        # For now, let's just use the existing logic in process
        return False # Placeholder if needed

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
            self._header("§ 7 Advanced Model Training: Regression Competition", "#673ab7", f"Finding the best regressor for target: <b>{target}</b>"),
            {
                "type": "markdown",
                "source": "### **Multi-Model Regression Competition**\n"
                          "We compare several regression algorithms to find the one with the lowest error and highest R² score."
            },
            {
                "type": "code",
                "source": f"""from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import shap
import pandas as pd
import numpy as np

# 1. Preparation
X = pd.get_dummies(df.drop(columns=['{target}']), drop_first=True)
y = df['{target}']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Model Competition
models = {{
    'XGBoost': XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42),
    'Ridge Regression': Ridge(alpha=1.0),
    'Lasso Regression': Lasso(alpha=0.1)
}}

best_r2 = -np.inf
best_model = None
best_model_name = ""

print("--- Starting Regression Competition ---")
for name, model in models.items():
    try:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        print(f"{{name}}: R² Score = {{r2:.4f}}")
        
        if r2 > best_r2:
            best_r2 = r2
            best_model = model
            best_model_name = name
    except Exception as e:
        print(f"Error training {{name}}: {{e}}")

# 3. Save the Winner
print(f"\\n🏆 Winner: {{best_model_name}} with R² = {{best_r2:.4f}}!")
joblib.dump(best_model, 'model.joblib')
with open('best_model_name.txt', 'w') as f:
    f.write(best_model_name)

# 4. Final Evaluation
y_pred = best_model.predict(X_test)
print(f"\\n--- Final Metrics ({{best_model_name}}) ---")
print(f"MAE: {{mean_absolute_error(y_test, y_pred):.4f}}")
print(f"RMSE: {{np.sqrt(mean_squared_error(y_test, y_pred)):.4f}}")

# 5. SHAP Analysis
print("\\n--- SHAP Explanations (Interpretability) ---")
try:
    shap_subset = X_test.sample(min(100, len(X_test)), random_state=42)
    if best_model_name in ['XGBoost', 'Random Forest']:
        explainer = shap.TreeExplainer(best_model)
    else:
        explainer = shap.LinearExplainer(best_model, X_train)
        
    shap_values = explainer.shap_values(shap_subset)
    
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, shap_subset, show=False)
    plt.title(f'SHAP Summary: {{best_model_name}}', fontsize=14)
    plt.show()
except Exception as e:
    print(f"SHAP Analysis skipped: {{e}}")"""
            },
            self._header("§ 8 Model Export & Verification", "#673ab7", "Reloading the <b>Best Model</b> and performing inference."),
            {
                "type": "code",
                "source": f"""# 1. Reload the winner
reloaded_model = joblib.load('model.joblib')
with open('best_model_name.txt', 'r') as f:
    saved_model_name = f.read()

print(f"--- Verification: Loaded Model '{{saved_model_name}}' ---")

# 2. Perform Inference Example
sample_idx = np.random.randint(0, len(X_test))
sample_input = X_test.iloc[[sample_idx]]
true_value = y_test.iloc[sample_idx]
pred_value = reloaded_model.predict(sample_input)[0]

print(f"Sample Index: {{sample_idx}}")
print(f"True Value: {{true_value:.4f}}")
print(f"Predicted Value: {{pred_value:.4f}}")
print(f"Error: {{abs(true_value - pred_value):.4f}}")

# 3. Global Importance
try:
    importance = reloaded_model.feature_importances_
    feature_names = X.columns
    feat_imp_df = pd.DataFrame({{'Feature': feature_names, 'Importance': importance}})
    feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False).head(10)

    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feat_imp_df, palette='viridis')
    plt.title(f'Top 10 Features ({{saved_model_name}})')
    plt.show()
except:
    print("Feature importance plot skipped.")
"""
            }
        ]

    def _generate_binary_classification_cells(self, target):
        return [
            self._header("§ 7 Advanced Model Training: Classification Competition", "#3f51b5", f"Finding the best model for target: <b>{target}</b>"),
            {
                "type": "markdown",
                "source": "### **Multi-Model Competition**\n"
                          "We evaluate multiple classification algorithms to identify the most accurate predictor for this dataset."
            },
            {
                "type": "code",
                "source": f"""from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import joblib
import shap
import pandas as pd
import numpy as np

# 1. Preparation
X = pd.get_dummies(df.drop(columns=['{target}']), drop_first=True)
y = df['{target}']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Model Competition
models = {{
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6, random_state=42, eval_metric='logloss'),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
}}

results = []
best_acc = -1
best_model = None
best_model_name = ""

print("--- Starting Model Competition ---")
for name, model in models.items():
    try:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results.append({{'Model': name, 'Accuracy': acc}})
        print(f"{{name}}: Accuracy = {{acc:.4f}}")
        
        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_model_name = name
    except Exception as e:
        print(f"Error training {{name}}: {{e}}")

# 3. Select and Save the Best Model
print(f"\\n🏆 Winner: {{best_model_name}} with {{best_acc:.4f}} accuracy!")
joblib.dump(best_model, 'model.joblib')
with open('best_model_name.txt', 'w') as f:
    f.write(best_model_name)

# 4. Detailed Evaluation of Winner
y_pred = best_model.predict(X_test)
print(f"\\n--- Final Report ({{best_model_name}}) ---")
print(classification_report(y_test, y_pred))

# 5. SHAP Analysis for Winner
print("\\n--- SHAP Explanations (Interpretability) ---")
try:
    shap_subset = X_test.sample(min(100, len(X_test)), random_state=42)
    # Tree-based explainer for RF/XGB, Linear for LogReg
    if best_model_name in ['Random Forest', 'XGBoost']:
        explainer = shap.TreeExplainer(best_model)
    else:
        explainer = shap.LinearExplainer(best_model, X_train)
        
    shap_values = explainer.shap_values(shap_subset)
    
    if isinstance(shap_values, list):
        target_shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        target_shap_values = shap_values
        
    plt.figure(figsize=(10, 6))
    shap.summary_plot(target_shap_values, shap_subset, show=False)
    plt.title(f'SHAP Summary: {{best_model_name}}', fontsize=14)
    plt.show()
except Exception as e:
    print(f"SHAP Analysis skipped: {{e}}")"""
            },
            self._header("§ 8 Model Export & Verification", "#3f51b5", "Reloading the <b>Best Model</b> and performing inference."),
            {
                "type": "code",
                "source": f"""# 1. Reload the winner
reloaded_model = joblib.load('model.joblib')
with open('best_model_name.txt', 'r') as f:
    saved_model_name = f.read()

print(f"--- Verification: Loaded Model '{{saved_model_name}}' ---")

# 2. Perform Inference Example
sample_idx = np.random.randint(0, len(X_test))
sample_input = X_test.iloc[[sample_idx]]
true_class = y_test.iloc[sample_idx]
pred_class = reloaded_model.predict(sample_input)[0]

print(f"Sample Index: {{sample_idx}}")
print(f"True Class: {{true_class}}")
print(f"Predicted Class: {{pred_class}}")

# 3. Global Importance
try:
    importance = reloaded_model.feature_importances_
    feature_names = X.columns
    feat_imp_df = pd.DataFrame({{'Feature': feature_names, 'Importance': importance}})
    feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False).head(10)

    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feat_imp_df, palette='magma')
    plt.title(f'Top 10 Features ({{saved_model_name}})')
    plt.show()
except:
    print("Feature importance plot skipped (not supported by this model type).")
"""
            }
        ]

    def _generate_multiclass_cells(self, target):
        return [
            self._header("§ 7 Advanced Model Training: Multi-class Competition", "#009688", f"Finding the best model for target: <b>{target}</b>"),
            {
                "type": "code",
                "source": f"""from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import shap
import pandas as pd
import numpy as np

# 1. Preparation
le = LabelEncoder()
y = le.fit_transform(df['{target}'])
X = pd.get_dummies(df.drop(columns=['{target}']), drop_first=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Model Competition
models = {{
    'XGBoost': XGBClassifier(n_estimators=200, eval_metric='mlogloss', random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
}}

results = []
best_acc = -1
best_model = None
best_model_name = ""

print("--- Starting Multi-class Competition ---")
for name, model in models.items():
    try:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results.append({{'Model': name, 'Accuracy': acc}})
        print(f"{{name}}: Accuracy = {{acc:.4f}}")
        
        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_model_name = name
    except Exception as e:
        print(f"Error training {{name}}: {{e}}")

# 3. Select and Save the Best Model
print(f"\\n🏆 Winner: {{best_model_name}} with {{best_acc:.4f}} accuracy!")
joblib.dump(best_model, 'model.joblib')
with open('best_model_name.txt', 'w') as f:
    f.write(best_model_name)

# 4. Final Evaluation
y_pred = best_model.predict(X_test)
print(f"\\n--- Final Report ({{best_model_name}}) ---")
print(classification_report(y_test, y_pred))

# 5. SHAP Analysis
print("\\n--- SHAP Explanations (Interpretability) ---")
try:
    shap_subset = X_test.sample(min(100, len(X_test)), random_state=42)
    if best_model_name in ['Random Forest', 'XGBoost']:
        explainer = shap.TreeExplainer(best_model)
    else:
        explainer = shap.LinearExplainer(best_model, X_train)
        
    shap_values = explainer.shap_values(shap_subset)
    
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, shap_subset, show=False)
    plt.title(f'SHAP Summary: {{best_model_name}}', fontsize=14)
    plt.show()
except Exception as e:
    print(f"SHAP Analysis skipped: {{e}}")"""
            },
            self._header("§ 8 Model Export & Verification", "#009688", "Reloading the <b>Best Model</b> and performing inference."),
            {
                "type": "code",
                "source": f"""# 1. Reload the winner
reloaded_model = joblib.load('model.joblib')
with open('best_model_name.txt', 'r') as f:
    saved_model_name = f.read()

print(f"--- Verification: Loaded Model '{{saved_model_name}}' ---")

# 2. Perform Inference Example
sample_idx = np.random.randint(0, len(X_test))
sample_input = X_test.iloc[[sample_idx]]
true_class_enc = y_test[sample_idx]
pred_class_enc = reloaded_model.predict(sample_input)[0]

print(f"Sample Index: {{sample_idx}}")
print(f"True Class (Encoded): {{true_class_enc}}")
print(f"Predicted Class (Encoded): {{pred_class_enc}}")

# 3. Global Importance
try:
    importance = reloaded_model.feature_importances_
    feature_names = X.columns
    feat_imp_df = pd.DataFrame({{'Feature': feature_names, 'Importance': importance}})
    feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False).head(10)

    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feat_imp_df, palette='plasma')
    plt.title(f'Top 10 Features ({{saved_model_name}})')
    plt.show()
except:
    print("Feature importance plot skipped.")
"""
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
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

text_col = [col for col in df.columns if df[col].dtype == 'object'][0]
X, y = df[text_col], df['{target}']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

text_clf = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1,2), max_features=5000)), 
    ('clf', MultinomialNB(alpha=0.1))
])
text_clf.fit(X_train, y_train)

y_pred = text_clf.predict(X_test)
print(f"Text Accuracy: {{text_clf.score(X_test, y_test):.4f}}")
print("\\nNLP Performance Report:\\n", classification_report(y_test, y_pred))

# Feature Importance (Top Words)
print("\\n--- NLP Feature Importance (Top Words) ---")
tfidf = text_clf.named_steps['tfidf']
clf = text_clf.named_steps['clf']
feature_names = tfidf.get_feature_names_out()

for i, class_label in enumerate(clf.classes_):
    top10 = np.argsort(clf.feature_log_prob_[i])[-10:]
    print(f"Top 10 words for class {{class_label}}: {{', '.join(feature_names[top10][::-1])}}")

joblib.dump(text_clf, 'model.joblib')"""
            },
            self._header("§ 8 Model Export & Verification", "#795548", "Reloading the NLP pipeline and verifying predictions."),
            {
                "type": "code",
                "source": """# 1. Reload the pipeline
reloaded_pipe = joblib.load('model.joblib')

# 2. Perform Inference Example
sample_idx = np.random.randint(0, len(X_test))
sample_text = X_test.iloc[sample_idx]
true_label = y_test.iloc[sample_idx]
pred_label = reloaded_pipe.predict([sample_text])[0]

print(f"--- Inference Verification ---")
print(f"Sample Text: {{sample_text[:100]}}...")
print(f"True Label: {{true_label}}")
print(f"Predicted Label: {{pred_label}}")
"""
            }
        ]

    def _generate_time_series_cells(self, df):
        return [
            self._header("§ 7 Advanced Time Series Analysis", "#e91e63", "Temporal forecasting using <b>ARIMA & Diagnostics</b>"),
            {
                "type": "code",
                "source": """from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import joblib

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

joblib.dump(model_fit, 'model.joblib')"""
            },
            self._header("§ 8 Model Export & Forecast Analysis", "#e91e63", "Reloading the time-series model and forecasting."),
            {
                "type": "code",
                "source": """# 1. Reload the model
reloaded_ts_model = joblib.load('model.joblib')

# 2. Forecast Next 10 Steps
forecast = reloaded_ts_model.forecast(steps=10)
plt.figure(figsize=(10, 6))
plt.plot(y.tail(50), label='Historical Data', color='blue')
plt.plot(range(len(y), len(y)+10), forecast, label='Forecasted Values', color='red', linestyle='--')
plt.title('Time Series Forecast: Next 10 Periods')
plt.xlabel('Time Step')
plt.ylabel('Value')
plt.legend()
plt.show()

print("\\nAnalysis: The red dashed line represents the model's predicted future values based on reloaded weights.")
"""
            }
        ]

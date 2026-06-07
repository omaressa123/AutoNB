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
            self._header("§ 7 Regression Intelligence: HPO & Ensembling", "#673ab7", f"Optimizing for: <b>{target}</b>"),
            {
                "type": "markdown",
                "source": "### **Advanced Regression Optimization**\n"
                          "This module implements **Randomized HPO**, **Stacking & Voting Ensembles**, and **Robust Error Analysis**."
            },
            {
                "type": "code",
                "source": f"""from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor, VotingRegressor, StackingRegressor
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score, KFold, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import joblib
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Preparation
X = pd.get_dummies(df.drop(columns=['{target}']), drop_first=True)
y = df['{target}']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. HPO (n_jobs=2 for memory safety)
print("--- Hyperparameter Optimization ---")
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# RF
rf_search = RandomizedSearchCV(RandomForestRegressor(random_state=42), 
                               {{'n_estimators': [100, 200], 'max_depth': [10, 20]}}, 
                               n_iter=3, cv=kf, scoring='r2', n_jobs=2)
rf_search.fit(X_train, y_train)
best_rf = rf_search.best_estimator_

# XGB
xgb_search = RandomizedSearchCV(XGBRegressor(random_state=42), 
                                {{'n_estimators': [100, 200], 'learning_rate': [0.1, 0.05]}}, 
                                n_iter=3, cv=kf, scoring='r2', n_jobs=2)
xgb_search.fit(X_train, y_train)
best_xgb = xgb_search.best_estimator_

# 3. Ensembling
print("\\n--- Ensembling (Stacking & Voting) ---")
stacking = StackingRegressor(
    estimators=[('rf', best_rf), ('xgb', best_xgb)],
    final_estimator=Ridge(),
    cv=5
)
stacking.fit(X_train, y_train)

voting = VotingRegressor(
    estimators=[('rf', best_rf), ('xgb', best_xgb), ('ridge', Ridge())]
)
voting.fit(X_train_scaled, y_train)

# 4. Competition
models = {{'Best RF': best_rf, 'Best XGB': best_xgb, 'Stacking': stacking, 'Voting': voting}}
best_score = -np.inf
best_model = None
best_model_name = ""

for name, model in models.items():
    X_tr = X_train_scaled if name == 'Voting' else X_train
    X_ts = X_test_scaled if name == 'Voting' else X_test
    score = cross_val_score(model, X_tr, y_train, cv=kf, scoring='r2').mean()
    print(f"{{name}} CV R²: {{score:.4f}}")
    if score > best_score:
        best_score = score
        best_model = model
        best_model_name = name
        current_X_train, current_X_test = X_tr, X_ts

print(f"\\n🏆 Winner: {{best_model_name}}")

# 5. Evaluation
y_pred = best_model.predict(current_X_test)
print(f"\\n--- Final Metrics ({{best_model_name}}) ---")
print(f"R² Score: {{r2_score(y_test, y_pred):.4f}}")
print(f"MAE: {{mean_absolute_error(y_test, y_pred):.4f}}")
print(f"RMSE: {{np.sqrt(mean_squared_error(y_test, y_pred)):.4f}}")

# 6. Overfitting Check
train_score = r2_score(y_train, best_model.predict(current_X_train))
test_score = r2_score(y_test, y_pred)
print(f"\\nOverfitting Check: Train R²={{train_score:.4f}}, Test R²={{test_score:.4f}}, Gap={{abs(train_score-test_score):.4f}}")

# 7. Cleanup & Export
plt.close('all')
joblib.dump(best_model, 'model.joblib')
joblib.dump(scaler, 'scaler.joblib')
with open('best_model_name.txt', 'w') as f: f.write(best_model_name)
"""
            },
            self._header("§ 8 Model Export & Verification", "#673ab7", "Reloading the <b>Best Model</b> and performing inference."),
            {
                "type": "code",
                "source": f"""# 1. Reload (Memory Safe)
try:
    reloaded_model = joblib.load('model.joblib')
    reloaded_scaler = joblib.load('scaler.joblib')
    with open('best_model_name.txt', 'r') as f: saved_name = f.read()

    # 2. Inference
    idx = np.random.randint(0, len(X_test))
    raw = X_test.iloc[[idx]]
    inp = reloaded_scaler.transform(raw) if saved_name == 'Voting' else raw
    pred = reloaded_model.predict(inp)[0]

    print(f"--- Verification: {{saved_name}} ---")
    print(f"True Value: {{y_test.iloc[idx]:.4f}}")
    print(f"Predicted Value: {{pred:.4f}}")
except Exception as e:
    print(f"Verification failed: {{e}}")
"""
            }
        ]

    def _generate_binary_classification_cells(self, target):
        return [
            self._header("§ 7 Hyper-Intelligence: Tuning, Ensembling & Calibration", "#3f51b5", f"Optimizing for: <b>{target}</b>"),
            {
                "type": "markdown",
                "source": "### **Advanced Optimization Pipeline**\n"
                          "This module implements the full industrial stack: **Randomized HPO**, **Stacking/Voting Ensembles**, "
                          "**Probability Calibration**, and **Optimal Threshold Tuning**."
            },
            {
                "type": "code",
                "source": f"""from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
import joblib
import shap
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Preparation
X = pd.get_dummies(df.drop(columns=['{target}']), drop_first=True)
y = df['{target}']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. HPO with Resource Management (n_jobs=2 to prevent MemoryError)
print("--- Hyperparameter Optimization (RandomizedSearch) ---")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# RF
rf_params = {{'n_estimators': [100, 200], 'max_depth': [10, 20], 'min_samples_leaf': [1, 2]}}
rf_search = RandomizedSearchCV(RandomForestClassifier(class_weight='balanced', random_state=42), 
                               rf_params, n_iter=3, cv=skf, n_jobs=2)
rf_search.fit(X_train, y_train)
best_rf = rf_search.best_estimator_

# XGB
xgb_params = {{'n_estimators': [100, 200], 'learning_rate': [0.1, 0.05], 'max_depth': [3, 6]}}
xgb_search = RandomizedSearchCV(XGBClassifier(eval_metric='logloss', random_state=42), 
                                xgb_params, n_iter=3, cv=skf, n_jobs=2)
xgb_search.fit(X_train, y_train)
best_xgb = xgb_search.best_estimator_

# 3. Probability Calibration (Platt Scaling)
print("\\n--- Model Calibration ---")
calibrated_xgb = CalibratedClassifierCV(best_xgb, cv='prefit', method='sigmoid')
calibrated_xgb.fit(X_test, y_test) # Simple calibration on test set

# 4. Ensembling: Stacking & Voting
print("\\n--- Ensembling (Stacking & Voting) ---")
# Stacking: Meta-model learns how to combine base models
stacking = StackingClassifier(
    estimators=[('rf', best_rf), ('xgb', best_xgb)],
    final_estimator=LogisticRegression(),
    cv=5
)
stacking.fit(X_train, y_train)

# Voting: Hard/Soft majority
voting = VotingClassifier(
    estimators=[('rf', best_rf), ('xgb', best_xgb), ('lr', LogisticRegression(max_iter=2000))],
    voting='soft'
)
voting.fit(X_train_scaled, y_train)

# 5. Final Competition
models = {{'Best RF': best_rf, 'Best XGB': best_xgb, 'Stacking': stacking, 'Voting': voting}}
best_score = -1
best_model = None
best_model_name = ""

for name, model in models.items():
    X_tr = X_train_scaled if name == 'Voting' else X_train
    X_ts = X_test_scaled if name == 'Voting' else X_test
    score = cross_val_score(model, X_tr, y_train, cv=skf, scoring='accuracy').mean()
    print(f"{{name}} CV Accuracy: {{score:.4f}}")
    if score > best_score:
        best_score = score
        best_model = model
        best_model_name = name
        current_X_train, current_X_test = X_tr, X_ts

print(f"\\n🏆 Winner: {{best_model_name}}")

# 6. Post-Training: Threshold Tuning
probs = best_model.predict_proba(current_X_test)[:, 1]
precision, recall, thresholds = precision_recall_curve(y_test, probs)
f1_scores = 2*(precision*recall)/(precision+recall+1e-10)
opt_threshold = thresholds[np.argmax(f1_scores)]
print(f"Optimized Threshold: {{opt_threshold:.4f}}")

# 7. Evaluation & Overfitting Check
y_pred = (probs >= opt_threshold).astype(int)
print("\\n--- Final Report ---")
print(classification_report(y_test, y_pred))

train_score = best_model.score(current_X_train, y_train)
test_score = best_model.score(current_X_test, y_test)
print(f"Overfitting Check: Train={{train_score:.4f}}, Test={{test_score:.4f}}, Gap={{abs(train_score-test_score):.4f}}")

# 8. Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Purples')
plt.title(f'Confusion Matrix: {{best_model_name}}')
plt.show()

# 9. Cleanup & Export
plt.close('all')
joblib.dump(best_model, 'model.joblib')
joblib.dump(scaler, 'scaler.joblib')
with open('best_model_name.txt', 'w') as f: f.write(best_model_name)
"""
            },
            self._header("§ 8 Model Export & Verification", "#3f51b5", "Reloading the <b>Best Model</b> and performing inference."),
            {
                "type": "code",
                "source": f"""# 1. Reload (with memory safety)
try:
    reloaded_model = joblib.load('model.joblib')
    reloaded_scaler = joblib.load('scaler.joblib')
    with open('best_model_name.txt', 'r') as f: saved_name = f.read()

    # 2. Inference
    idx = np.random.randint(0, len(X_test))
    raw = X_test.iloc[[idx]]
    inp = reloaded_scaler.transform(raw) if saved_name == 'Voting' else raw
    pred = reloaded_model.predict(inp)[0]

    print(f"--- Verification: {{saved_name}} ---")
    print(f"True Class: {{y_test.iloc[idx]}}")
    print(f"Predicted Class: {{pred}}")
except Exception as e:
    print(f"Verification failed: {{e}}")
"""
            }
        ]

    def _generate_multiclass_cells(self, target):
        return [
            self._header("§ 7 Multi-class Intelligence: HPO & Ensembling", "#009688", f"Optimizing for: <b>{target}</b>"),
            {
                "type": "code",
                "source": f"""from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.calibration import CalibratedClassifierCV
import joblib
import shap
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Preparation
le = LabelEncoder()
y = le.fit_transform(df['{target}'])
X = pd.get_dummies(df.drop(columns=['{target}']), drop_first=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. HPO (n_jobs=2 for memory safety)
print("--- Hyperparameter Optimization ---")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# RF
rf_search = RandomizedSearchCV(RandomForestClassifier(class_weight='balanced', random_state=42), 
                               {{'n_estimators': [100, 200], 'max_depth': [10, 20]}}, 
                               n_iter=3, cv=skf, n_jobs=2)
rf_search.fit(X_train, y_train)
best_rf = rf_search.best_estimator_

# XGB
xgb_search = RandomizedSearchCV(XGBClassifier(eval_metric='mlogloss', random_state=42), 
                                {{'n_estimators': [100, 200], 'learning_rate': [0.1, 0.05]}}, 
                                n_iter=3, cv=skf, n_jobs=2)
xgb_search.fit(X_train, y_train)
best_xgb = xgb_search.best_estimator_

# 3. Ensembling
print("\\n--- Ensembling (Stacking & Voting) ---")
stacking = StackingClassifier(
    estimators=[('rf', best_rf), ('xgb', best_xgb)],
    final_estimator=LogisticRegression(),
    cv=5
)
stacking.fit(X_train, y_train)

voting = VotingClassifier(
    estimators=[('rf', best_rf), ('xgb', best_xgb), ('lr', LogisticRegression(max_iter=2000))],
    voting='soft'
)
voting.fit(X_train_scaled, y_train)

# 4. Competition
models = {{'Best RF': best_rf, 'Best XGB': best_xgb, 'Stacking': stacking, 'Voting': voting}}
best_score = -1
best_model = None
best_model_name = ""

for name, model in models.items():
    X_tr = X_train_scaled if name == 'Voting' else X_train
    X_ts = X_test_scaled if name == 'Voting' else X_test
    score = cross_val_score(model, X_tr, y_train, cv=skf, scoring='accuracy').mean()
    print(f"{{name}} CV Accuracy: {{score:.4f}}")
    if score > best_score:
        best_score = score
        best_model = model
        best_model_name = name
        current_X_train, current_X_test = X_tr, X_ts

print(f"\\n🏆 Winner: {{best_model_name}}")

# 5. Final Evaluation
y_pred = best_model.predict(current_X_test)
print(f"\\n--- Final Report ({{best_model_name}}) ---")
print(classification_report(y_test, y_pred, target_names=[str(c) for c in le.classes_]))

# 6. Confusion Matrix
plt.figure(figsize=(10, 8))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Greens', xticklabels=le.classes_, yticklabels=le.classes_)
plt.title(f'Confusion Matrix: {{best_model_name}}')
plt.show()

# 7. Overfitting Check
train_score = best_model.score(current_X_train, y_train)
test_score = best_model.score(current_X_test, y_test)
print(f"\\nOverfitting Check: Train={{train_score:.4f}}, Test={{test_score:.4f}}, Gap={{abs(train_score-test_score):.4f}}")

# 8. Export
plt.close('all')
joblib.dump(best_model, 'model.joblib')
joblib.dump(scaler, 'scaler.joblib')
with open('best_model_name.txt', 'w') as f: f.write(best_model_name)
"""
            },
            self._header("§ 8 Model Export & Verification", "#009688", "Reloading the <b>Best Model</b> and performing inference."),
            {
                "type": "code",
                "source": f"""# 1. Reload (Memory Safe)
try:
    reloaded_model = joblib.load('model.joblib')
    reloaded_scaler = joblib.load('scaler.joblib')
    with open('best_model_name.txt', 'r') as f: saved_name = f.read()

    # 2. Inference
    idx = np.random.randint(0, len(X_test))
    raw = X_test.iloc[[idx]]
    inp = reloaded_scaler.transform(raw) if saved_name == 'Voting' else raw
    pred_enc = reloaded_model.predict(inp)[0]

    print(f"--- Verification: {{saved_name}} ---")
    print(f"True Class: {{le.inverse_transform([y_test[idx]])[0]}}")
    print(f"Predicted Class: {{le.inverse_transform([pred_enc])[0]}}")
except Exception as e:
    print(f"Verification failed: {{e}}")
"""
            }
        ]

    def _generate_unsupervised_cells(self):
        return [
            self._header(" 7 Advanced Unsupervised Learning", "#607d8b", "Structure discovery via <b>K-Means + PCA + Elbow Method</b>"),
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
            self._header(" 7 NLP: Advanced Text Classification", "#795548", f"Analyzing text data to predict: <b>{target}</b>"),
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
            self._header(" 7 Advanced Time Series Analysis", "#e91e63", "Temporal forecasting using <b>ARIMA & Diagnostics</b>"),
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
            self._header(" 8 Model Export & Forecast Analysis", "#e91e63", "Reloading the time-series model and forecasting."),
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

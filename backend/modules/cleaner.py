import os
import json
import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any
from .auditor import Auditor
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

class Cleaner:
    def __init__(self):
        self.auditor = Auditor()

    async def process(self, df: pd.DataFrame, instruction: str) -> Tuple[List[Dict[str, Any]], pd.DataFrame, Dict[str, Any]]:
        df_new = df.copy()
        code_steps = []
        instruction_lower = instruction.lower()
        
        # 1. Missing Value Treatment (Category 1)
        if any(word in instruction_lower for word in ["missing", "null", "impute", "fill"]):
            missing_rate = df.isnull().mean().max()
            # Filter for numeric columns that are NOT entirely empty
            numeric_cols = df_new.select_dtypes(include=[np.number]).columns
            valid_numeric_cols = [col for col in numeric_cols if df_new[col].notnull().any()]
            all_null_cols = [col for col in numeric_cols if df_new[col].isnull().all()]
            
            # Selection Guide Implementation
            if missing_rate < 0.05:
                # Simple Mean/Median Imputation
                if "median" in instruction_lower:
                    df_new[valid_numeric_cols] = df_new[valid_numeric_cols].fillna(df_new[valid_numeric_cols].median())
                    code_steps.append("df.fillna(df.median(numeric_only=True), inplace=True)")
                else:
                    df_new[valid_numeric_cols] = df_new[valid_numeric_cols].fillna(df_new[valid_numeric_cols].mean())
                    code_steps.append("df.fillna(df.mean(numeric_only=True), inplace=True)")
            
            elif 0.05 <= missing_rate < 0.30:
                # KNN Imputation
                if valid_numeric_cols:
                    imputer = KNNImputer(n_neighbors=5)
                    df_new[valid_numeric_cols] = imputer.fit_transform(df_new[valid_numeric_cols])
                    code_steps.append("from sklearn.impute import KNNImputer\nimputer = KNNImputer(n_neighbors=5)\nnumeric_cols = df.select_dtypes('number').columns\nvalid_cols = [c for c in numeric_cols if df[c].notnull().any()]\ndf[valid_cols] = imputer.fit_transform(df[valid_cols])")
            
            elif 0.30 <= missing_rate < 0.50:
                # MICE (Iterative Imputer)
                if valid_numeric_cols:
                    imputer = IterativeImputer(random_state=42)
                    df_new[valid_numeric_cols] = imputer.fit_transform(df_new[valid_numeric_cols])
                    code_steps.append("from sklearn.experimental import enable_iterative_imputer\nfrom sklearn.impute import IterativeImputer\nimputer = IterativeImputer(random_state=42)\nnumeric_cols = df.select_dtypes('number').columns\nvalid_cols = [c for c in numeric_cols if df[c].notnull().any()]\ndf[valid_cols] = imputer.fit_transform(df[valid_cols])")
            
            else:
                # Fallback to robust IterativeImputer
                if valid_numeric_cols:
                    from sklearn.linear_model import BayesianRidge
                    imputer = IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=42)
                    df_new[valid_numeric_cols] = imputer.fit_transform(df_new[valid_numeric_cols])
                    code_steps.append("from sklearn.experimental import enable_iterative_imputer\nfrom sklearn.impute import IterativeImputer\nfrom sklearn.linear_model import BayesianRidge\nimputer = IterativeImputer(estimator=BayesianRidge(), random_state=42)\nnumeric_cols = df.select_dtypes('number').columns\nvalid_cols = [c for c in numeric_cols if df[c].notnull().any()]\ndf[valid_cols] = imputer.fit_transform(df[valid_cols])")

            # Drop columns that are still all null (they couldn't be imputed)
            if all_null_cols:
                df_new.drop(columns=all_null_cols, inplace=True)
                code_steps.append(f"df.drop(columns={all_null_cols}, inplace=True) # Dropped columns with no observed values")

        # 2. Outlier Detection & Treatment (Category 2)
        if any(word in instruction_lower for word in ["outlier", "anomaly", "iqr", "z-score"]):
            numeric_cols = df_new.select_dtypes(include=[np.number]).columns
            
            if "isolation forest" in instruction_lower or len(numeric_cols) > 5:
                # Multivariate: Isolation Forest
                iso = IsolationForest(contamination=0.05, random_state=42)
                outliers = iso.fit_predict(df_new[numeric_cols].fillna(0))
                df_new = df_new[outliers == 1]
                code_steps.append("from sklearn.ensemble import IsolationForest\niso = IsolationForest(contamination=0.05, random_state=42)\noutliers = iso.fit_predict(df.select_dtypes('number').fillna(0))\ndf = df[outliers == 1]")
            
            elif "lof" in instruction_lower:
                # Density-based: LOF
                lof = LocalOutlierFactor(n_neighbors=20)
                outliers = lof.fit_predict(df_new[numeric_cols].fillna(0))
                df_new = df_new[outliers == 1]
                code_steps.append("from sklearn.neighbors import LocalOutlierFactor\nlof = LocalOutlierFactor(n_neighbors=20)\noutliers = lof.fit_predict(df.select_dtypes('number').fillna(0))\ndf = df[outliers == 1]")
            
            else:
                # Default: Tukey IQR
                for col in numeric_cols:
                    Q1, Q3 = df_new[col].quantile([0.25, 0.75])
                    IQR = Q3 - Q1
                    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
                    df_new[col] = np.clip(df_new[col], lower, upper)
                code_steps.append("# Tukey IQR Winsorization\nfor col in df.select_dtypes('number'):\n    Q1, Q3 = df[col].quantile([0.25, 0.75])\n    IQR = Q3 - Q1\n    df[col] = df[col].clip(lower=Q1 - 1.5*IQR, upper=Q3 + 1.5*IQR)")

        # 3. Duplicate Detection (Category 3.5)
        if any(word in instruction_lower for word in ["duplicate", "dedup"]):
            df_new = df_new.drop_duplicates()
            code_steps.append("df.drop_duplicates(inplace=True)")

        # 4. Standardisation (Category 5)
        if "standardize" in instruction_lower or "scale" in instruction_lower:
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            numeric_cols = df_new.select_dtypes(include=[np.number]).columns
            df_new[numeric_cols] = scaler.fit_transform(df_new[numeric_cols])
            code_steps.append("from sklearn.preprocessing import StandardScaler\nscaler = StandardScaler()\ndf[df.select_dtypes('number').columns] = scaler.fit_transform(df.select_dtypes('number'))")

        # Fallback automated cleaning
        if not code_steps:
            df_new = df_new.dropna(axis=1, how='all')
            code_steps.append("# Automated cleaning: Removed fully empty columns")

        # Final Audit
        audit_cells, q_after = await self.auditor.process(df_new)
        
        code_str = "\n".join(code_steps)
        cells = [
            {
                "type": "markdown",
                "source": f"<div style='padding:15px; background-color:#e8f5e9; border-radius:10px; border-left:5px solid #4caf50;'>"
                          f"<h2> 4 Advanced Data Cleaning</h2>"
                          f"Implementing mathematical foundations and ML-based repairs."
                          f"</div>"
            },
            {
                "type": "markdown",
                "source": f"### **Cleaning Logic Applied:**\n{instruction}"
            },
            {
                "type": "code",
                "source": code_str
            }
        ]
        
        return cells, df_new, q_after

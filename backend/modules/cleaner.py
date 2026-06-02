import os
import json
import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any
from .auditor import Auditor

class Cleaner:
    def __init__(self):
        self.auditor = Auditor()

    async def process(self, df: pd.DataFrame, instruction: str) -> Tuple[List[Dict[str, Any]], pd.DataFrame, Dict[str, Any]]:
        df_new = df.copy()
        code_steps = []
        instruction_lower = instruction.lower()

        if "missing" in instruction_lower or "null" in instruction_lower or "impute" in instruction_lower:
            numeric_cols = df_new.select_dtypes(include=[np.number]).columns
            if "median" in instruction_lower:
                df_new[numeric_cols] = df_new[numeric_cols].fillna(df_new[numeric_cols].median())
                code_steps.append("df.fillna(df.median(numeric_only=True), inplace=True)")
            elif "mean" in instruction_lower:
                df_new[numeric_cols] = df_new[numeric_cols].fillna(df_new[numeric_cols].mean())
                code_steps.append("df.fillna(df.mean(numeric_only=True), inplace=True)")
            else:
                for col in df_new.columns:
                    df_new[col] = df_new[col].fillna(df_new[col].mode()[0] if not df_new[col].mode().empty else np.nan)
                code_steps.append("for col in df.columns: df[col].fillna(df[col].mode()[0], inplace=True)")

        if "outlier" in instruction_lower or "iqr" in instruction_lower:
            numeric_cols = df_new.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                Q1 = df_new[col].quantile(0.25)
                Q3 = df_new[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
                df_new[col] = np.clip(df_new[col], lower, upper)
            code_steps.append("# Tukey IQR Winsorization\nfor col in df.select_dtypes('number'):\n    Q1, Q3 = df[col].quantile([0.25, 0.75])\n    IQR = Q3 - Q1\n    df[col] = df[col].clip(lower=Q1 - 1.5*IQR, upper=Q3 + 1.5*IQR)")

        if "duplicate" in instruction_lower or "dedup" in instruction_lower:
            df_new = df_new.drop_duplicates()
            code_steps.append("df.drop_duplicates(inplace=True)")

        if not code_steps:
            code_steps.append("# Applied basic automated cleaning (dropping empty columns)")
            df_new = df_new.dropna(axis=1, how='all')

        audit_cells, q_after = await self.auditor.process(df_new)
        
        code_str = "\n".join(code_steps)
        cells = [
            {
                "type": "markdown",
                "source": f"<div style='padding:15px; background-color:#e8f5e9; border-radius:10px; border-left:5px solid #4caf50;'>"
                          f"<h2>§ 4 Data Cleaning</h2>"
                          f"Applying automated transformations to resolve identified data quality issues."
                          f"</div>"
            },
            {
                "type": "markdown",
                "source": f"### **Applied Transformation:** {instruction}"
            },
            {
                "type": "code",
                "source": code_str
            }
        ]
        
        return cells, df_new, q_after

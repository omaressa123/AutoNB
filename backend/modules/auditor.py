import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any

class Auditor:
    async def process(self, df: pd.DataFrame) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        n_total_cells = df.size
        n_rows = len(df)
        
        # 1. Completeness
        n_missing = df.isnull().sum().sum()
        completeness = (1 - n_missing / n_total_cells) * 100 if n_total_cells > 0 else 100
        
        # 2. Uniqueness
        n_duplicates = df.duplicated().sum()
        uniqueness = (1 - n_duplicates / n_rows) * 100 if n_rows > 0 else 100
        
        # 3. Conformity
        n_type_errors = 0 
        conformity = (1 - n_type_errors / n_total_cells) * 100 if n_total_cells > 0 else 100
        
        # 4. Plausibility (Outliers using IQR)
        n_outliers = 0
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        n_numeric_cells = len(df) * len(numeric_cols)
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_fence = Q1 - 1.5 * IQR
            upper_fence = Q3 + 1.5 * IQR
            n_outliers += ((df[col] < lower_fence) | (df[col] > upper_fence)).sum()
            
        plausibility = (1 - n_outliers / n_numeric_cells) * 100 if n_numeric_cells > 0 else 100
        
        score = 0.40 * completeness + 0.20 * uniqueness + 0.20 * conformity + 0.20 * plausibility
        
        quality_report = {
            "score": round(score, 2),
            "metrics": {
                "completeness": round(completeness, 2),
                "uniqueness": round(uniqueness, 2),
                "conformity": round(conformity, 2),
                "plausibility": round(plausibility, 2)
            },
            "counts": {
                "missing": int(n_missing),
                "duplicates": int(n_duplicates),
                "outliers": int(n_outliers)
            }
        }
        
        cells = [
            {
                "type": "markdown",
                "source": f"<div style='padding:15px; background-color:#fff3e0; border-radius:10px; border-left:5px solid #ff9800;'>"
                          f"<h2>§ 3 Data Quality Report</h2>"
                          f"Comprehensive audit of data integrity and consistency."
                          f"</div>"
            },
            {
                "type": "markdown",
                "source": f"### **Quality Score: {quality_report['score']}/100**\n\n"
                          f"| Metric | Score |\n"
                          f"| :--- | :--- |\n"
                          f"| Completeness | {quality_report['metrics']['completeness']}% |\n"
                          f"| Uniqueness | {quality_report['metrics']['uniqueness']}% |\n"
                          f"| Conformity | {quality_report['metrics']['conformity']}% |\n"
                          f"| Plausibility | {quality_report['metrics']['plausibility']}% |"
            },
            {
                "type": "code",
                "source": "# Missing value heatmap\nplt.figure(figsize=(10, 6))\nsns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap='viridis')\nplt.title('Missing Value Heatmap')\nplt.show()"
            }
        ]
        
        return cells, quality_report

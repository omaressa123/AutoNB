import pandas as pd
import os
from typing import Tuple, List, Dict, Any

class Ingestor:
    async def process(self, file_path: str) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Dict[str, Any]]:
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.csv':
            df = pd.read_csv(file_path)
        elif ext in ['.xlsx', '.xls']:
            df = pd.read_excel(file_path)
        elif ext == '.json':
            df = pd.read_json(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

        schema = {
            "columns": df.columns.tolist(),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "shape": df.shape
        }

        cells = [
            {
                "type": "markdown",
                "source": "<div style='padding:15px; background-color:#e3f2fd; border-radius:10px; border-left:5px solid #2196f3;'>"
                          "<h1>§ 1 Setup & Imports</h1>"
                          "Initial configuration and library loading."
                          "</div>"
            },
            {
                "type": "code",
                "source": "import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nimport os\n\n# Set random seed\nnp.random.seed(42)\nsns.set_theme(style='whitegrid')"
            },
            {
                "type": "markdown",
                "source": "<div style='padding:15px; background-color:#f3e5f5; border-radius:10px; border-left:5px solid #9c27b0;'>"
                          "<h2>§ 2 Data Loading & Schema</h2>"
                          "Loading the raw dataset and inspecting its structural integrity."
                          "</div>"
            },
            {
                "type": "code",
                "source": f"df = pd.read_csv('{os.path.basename(file_path)}')\nprint(f'Shape: {{df.shape}}')\nprint(df.dtypes)\ndf.head()"
            }
        ]

        return df, cells, schema

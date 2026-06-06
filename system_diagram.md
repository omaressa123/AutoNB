# AutoNB System Architecture Diagram

This diagram illustrates the flow of data through the **AutoNB** system, highlighting the modular pipeline, the AutoML competition logic, and the scientific explainability layer.

```mermaid
graph TD
    %% Entry Point
    User([User]) -->|Upload CSV/XLSX/JSON| Frontend[Vanilla JS Frontend]
    Frontend -->|POST /api/session/upload| API[FastAPI Backend]

    subgraph "Modular Processing Pipeline"
        API --> Ingestor[Ingestor: Data Parsing]
        Ingestor --> Auditor[Auditor: Quality Scoring]
        Auditor --> Cleaner[Cleaner: KNN/MICE Imputation]
        Cleaner --> Explorer[Explorer: Advanced EDA]
        Explorer --> Modeler[Modeler: AutoML Intelligence]
    end

    subgraph "Modeler: AutoML Competition"
        Modeler --> Detect[Task Detection: Reg/Clf/TS/NLP]
        Detect --> Competition{Model Competition}
        
        subgraph "Classification Path"
            Competition --> RF[Random Forest]
            Competition --> XGB[XGBoost]
            Competition --> LR[Logistic Regression]
        end

        subgraph "Regression Path"
            Competition --> XGBR[XGBoost Reg]
            Competition --> RFR[Random Forest Reg]
            Competition --> Ridge[Ridge/Lasso]
        end

        RF & XGB & LR & XGBR & RFR & Ridge --> Eval[5-Fold Cross-Validation]
        Eval --> Winner[Select Winner & Save model.joblib]
    end

    subgraph "Scientific Explainability"
        Winner --> SHAP[SHAP Analysis: Beeswarm & Importance Plots]
    end

    subgraph "Notebook Generation"
        SHAP --> Assembler[Assembler: nbformat & nbconvert]
        Assembler --> Execution[Background Execution: IPykernel]
        Execution --> Output[Pre-executed .ipynb File]
    end

    Output -->|Download| User

    %% Styling
    style API fill:#f9f,stroke:#333,stroke-width:2px
    style Modeler fill:#bbf,stroke:#333,stroke-width:2px
    style Winner fill:#dfd,stroke:#333,stroke-width:2px
    style SHAP fill:#fdd,stroke:#333,stroke-width:2px
```

## Module Descriptions

1.  **Ingestor**: Handles multi-format data loading and initial structural analysis.
2.  **Auditor**: Calculates a mathematical quality score ($Q$) based on completeness and uniqueness.
3.  **Cleaner**: Implements robust imputation strategies (MICE, KNN) to handle missing data scientifically.
4.  **Explorer**: Performs multi-variate analysis, skewness checks, and automated visualization.
5.  **Modeler**: The core AutoML engine. It performs cross-validation across multiple algorithms to find the most stable model.
6.  **SHAP Layer**: Integrates game-theoretic explanations (Shapley values) for model interpretability.
7.  **Assembler**: Programmatically builds the Jupyter notebook, styles it with custom CSS, and executes all cells to provide an "instant result" experience.

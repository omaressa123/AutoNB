import pandas as pd
from typing import List, Dict, Any

class Explorer:
    async def process(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        cells = [
            {
                "type": "markdown",
                "source": "<div style='padding:15px; background-color:#e1f5fe; border-radius:10px; border-left:5px solid #03a9f4;'>"
                          "<h2>§ 5 Advanced Exploratory Data Analysis (EDA)</h2>"
                          "Detailed statistical analysis and multi-variate visualizations."
                          "</div>"
            },
            {
                "type": "markdown",
                "source": "### **1. Distribution & Statistical Moments**\n"
                          "Analyzing skewness and kurtosis to understand data distribution shapes."
            },
            {
                "type": "code",
                "source": """# Advanced statistical moments
stats_df = pd.DataFrame({
    'Mean': df.mean(numeric_only=True),
    'Median': df.median(numeric_only=True),
    'Skewness': df.skew(numeric_only=True),
    'Kurtosis': df.kurt(numeric_only=True)
})
print("Statistical Moments Analysis:")
display(stats_df.style.background_gradient(cmap='Blues'))

# Visualize distributions with KDE
numeric_cols = df.select_dtypes(include=['number']).columns
if not numeric_cols.empty:
    plt.figure(figsize=(12, len(numeric_cols)*3))
    for i, col in enumerate(numeric_cols):
        plt.subplot(len(numeric_cols), 1, i+1)
        sns.histplot(df[col], kde=True, color='#03a9f4')
        plt.title(f'Distribution of {col} (Skew: {df[col].skew():.2f})')
    plt.tight_layout()
    plt.show()"""
            },
            {
                "type": "markdown",
                "source": "### **2. Multi-variate Relationship Analysis**\n"
                          "Identifying deep correlations and clusters within features."
            },
            {
                "type": "code",
                "source": """# Correlation Heatmap with Diverging Palette
plt.figure(figsize=(10, 8))
corr = df.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, cmap='RdBu_r', center=0, fmt='.2f', square=True)
plt.title('Triangular Correlation Matrix', fontsize=16)
plt.show()

# Pairplot for top correlated features
top_features = corr.abs().unstack().sort_values(ascending=False).drop_duplicates()
top_features = top_features[top_features < 1].head(3).index
feature_list = list(set([item for sublist in top_features for item in sublist]))

if len(feature_list) > 1:
    print(f"Visualizing relationships between top correlated features: {feature_list}")
    sns.pairplot(df[feature_list], diag_kind='kde', plot_kws={'alpha': 0.6})
    plt.show()"""
            }
        ]
        return cells

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target
df = pd.DataFrame(X, columns=data.feature_names)
df['target'] = y

# Box plots for the first 10 features
fig, axes = plt.subplots(2, 5, figsize=(20, 8))
features = data.feature_names[:10]

for idx, feature in enumerate(features):
    row = idx // 5
    col = idx % 5
    df.boxplot(column=feature, by='target', ax=axes[row, col])
    axes[row, col].set_title(feature)
    axes[row, col].set_xlabel('Tumor Type (0=Malignant, 1=Benign)')
    axes[row, col].set_ylabel(feature)

plt.suptitle('')  # Remove automatic suptitle added by pandas
plt.tight_layout()
plt.savefig('feature_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# Correlation heatmap
correlation_matrix = df[data.feature_names].corr()
plt.figure(figsize=(20, 16))
sns.heatmap(correlation_matrix, cmap='coolwarm', center=0,
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Heatmap', fontsize=16)
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

"""
乳腺癌诊断系统 - 基于支持向量机（修复乱码版）
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_curve, auc, accuracy_score,
                             precision_score, recall_score, f1_score)
from sklearn.decomposition import PCA
import warnings

warnings.filterwarnings('ignore')

# ============ 彻底解决中文乱码 ============
# 方案：直接使用英文标签，避免所有中文显示问题
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style('whitegrid')

print("Font configuration: Using English labels to avoid encoding issues")


class BreastCancerDiagnosisSystem:
    """Breast Cancer Diagnosis System"""

    def __init__(self):
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.best_model = None

    def load_data(self):
        """Load dataset"""
        data = load_breast_cancer()
        self.X = data.data
        self.y = data.target
        self.feature_names = data.feature_names
        print(f"Data loaded: {self.X.shape[0]} samples, {self.X.shape[1]} features")

    def preprocess_data(self, test_size=0.2, random_state=42):
        """Data preprocessing"""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
        )

        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        print(f"Preprocessing done | Train: {self.X_train.shape}, Test: {self.X_test.shape}")

    def train_svm(self, kernel='rbf', optimize=True):
        """Train SVM model"""
        if optimize:
            param_grid = {
                'C': [0.1, 1, 10, 100, 1000],
                'gamma': [0.001, 0.01, 0.1, 1, 10]
            }
            grid_search = GridSearchCV(
                SVC(kernel=kernel, random_state=42),
                param_grid, cv=5, scoring='accuracy', n_jobs=-1
            )
            grid_search.fit(self.X_train_scaled, self.y_train)
            self.best_model = grid_search.best_estimator_
            print(f"Best parameters: {grid_search.best_params_}")
            print(f"Best CV score: {grid_search.best_score_:.4f}")
        else:
            self.best_model = SVC(kernel=kernel, random_state=42)
            self.best_model.fit(self.X_train_scaled, self.y_train)

        return self.best_model

    def evaluate_model(self, model=None):
        """Evaluate model performance"""
        if model is None:
            model = self.best_model

        y_pred = model.predict(self.X_test_scaled)

        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred,
                                    target_names=['Malignant', 'Benign']))

        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Malignant', 'Benign'],
                    yticklabels=['Malignant', 'Benign'])
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.ylabel('True Label', fontsize=13, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()

        return y_pred

    def plot_roc_curve(self, model=None):
        """Plot ROC curve"""
        if model is None:
            model = self.best_model

        y_score = model.decision_function(self.X_test_scaled)
        fpr, tpr, _ = roc_curve(self.y_test, y_score)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2.5,
                 label=f'ROC Curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=13, fontweight='bold')
        plt.ylabel('True Positive Rate', fontsize=13, fontweight='bold')
        plt.title('ROC Curve', fontsize=16, fontweight='bold', pad=20)
        plt.legend(loc="lower right", fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
        plt.show()

        print(f"\nAUC Score: {roc_auc:.4f}")

    def compare_models(self):
        """Compare multiple models"""
        models = {
            'SVM (Linear)': SVC(kernel='linear', random_state=42),
            'SVM (RBF)': SVC(kernel='rbf', C=10, gamma=0.01, random_state=42),
            'SVM (Poly)': SVC(kernel='poly', degree=3, random_state=42),
            'Logistic Regression': LogisticRegression(max_iter=10000, random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Naive Bayes': GaussianNB()
        }

        results = []
        for name, model in models.items():
            model.fit(self.X_train_scaled, self.y_train)
            y_pred = model.predict(self.X_test_scaled)

            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)

            cv_scores = cross_val_score(model, self.X_train_scaled,
                                        self.y_train, cv=5)

            results.append({
                'Model': name,
                'Accuracy': f'{accuracy:.4f}',
                'Precision': f'{precision:.4f}',
                'Recall': f'{recall:.4f}',
                'F1-Score': f'{f1:.4f}',
                'CV Mean': f'{cv_scores.mean():.4f}',
                'CV Std': f'{cv_scores.std():.4f}'
            })

        results_df = pd.DataFrame(results)
        print("\n" + "="*80)
        print("MODEL PERFORMANCE COMPARISON")
        print("="*80)
        print(results_df.to_string(index=False))
        print("="*80)

        return results_df

    def visualize_decision_boundary(self):
        """Visualize decision boundary (PCA to 2D)"""
        pca = PCA(n_components=2)
        X_train_pca = pca.fit_transform(self.X_train_scaled)
        X_test_pca = pca.transform(self.X_test_scaled)

        # Train 2D model
        svm_2d = SVC(kernel='rbf', C=10, gamma=0.01)
        svm_2d.fit(X_train_pca, self.y_train)

        # Create mesh grid
        h = 0.02
        x_min, x_max = X_train_pca[:, 0].min() - 1, X_train_pca[:, 0].max() + 1
        y_min, y_max = X_train_pca[:, 1].min() - 1, X_train_pca[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                             np.arange(y_min, y_max, h))

        Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)

        # Plot
        plt.figure(figsize=(12, 8))
        plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)

        plt.scatter(X_train_pca[self.y_train == 0, 0],
                    X_train_pca[self.y_train == 0, 1],
                    c='red', marker='o', s=50, edgecolors='k',
                    label='Malignant (Train)', alpha=0.7)
        plt.scatter(X_train_pca[self.y_train == 1, 0],
                    X_train_pca[self.y_train == 1, 1],
                    c='blue', marker='s', s=50, edgecolors='k',
                    label='Benign (Train)', alpha=0.7)
        plt.scatter(X_test_pca[:, 0], X_test_pca[:, 1],
                    c='green', marker='^', s=100, edgecolors='k',
                    label='Test Set', alpha=0.8)

        # Mark support vectors
        sv_indices = svm_2d.support_
        plt.scatter(X_train_pca[sv_indices, 0],
                    X_train_pca[sv_indices, 1],
                    s=200, linewidth=2, facecolors='none',
                    edgecolors='black', label='Support Vectors')

        var1 = pca.explained_variance_ratio_[0]
        var2 = pca.explained_variance_ratio_[1]

        plt.xlabel(f'PC1 (Variance: {var1:.2%})', fontsize=13, fontweight='bold')
        plt.ylabel(f'PC2 (Variance: {var2:.2%})', fontsize=13, fontweight='bold')
        plt.title('SVM Decision Boundary (PCA 2D)', fontsize=16, fontweight='bold', pad=20)
        plt.legend(fontsize=11, loc='best')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('decision_boundary.png', dpi=300, bbox_inches='tight')
        plt.show()

        print(f"\nCumulative variance explained by PC1 & PC2: {sum(pca.explained_variance_ratio_):.2%}")


# Main Program
if __name__ == "__main__":
    print("="*70)
    print(" BREAST CANCER DIAGNOSIS SYSTEM - Support Vector Machine (SVM)")
    print("="*70)

    system = BreastCancerDiagnosisSystem()

    print("\n[STEP 1] Loading dataset...")
    system.load_data()

    print("\n[STEP 2] Preprocessing data...")
    system.preprocess_data()

    print("\n[STEP 3] Training and optimizing SVM model...")
    system.train_svm(kernel='rbf', optimize=True)

    print("\n[STEP 4] Evaluating model performance...")
    system.evaluate_model()

    print("\n[STEP 5] Plotting ROC curve...")
    system.plot_roc_curve()

    print("\n[STEP 6] Comparing different models...")
    system.compare_models()

    print("\n[STEP 7] Visualizing decision boundary...")
    system.visualize_decision_boundary()

    print("\n" + "="*70)
    print(" ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nGenerated files:")
    print("  - confusion_matrix.png")
    print("  - roc_curve.png")
    print("  - decision_boundary.png")
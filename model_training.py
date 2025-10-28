"""
Model Training and Evaluation Module
Implements multiple classifiers and evaluation metrics
"""

import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns


class SpamClassifier:
    """Wrapper class for spam classification models"""
    
    def __init__(self, model_type='naive_bayes'):
        """
        Initialize classifier
        
        Parameters:
        -----------
        model_type : str
            Type of model: 'naive_bayes', 'logistic_regression', 'svm', 'random_forest'
        """
        self.model_type = model_type
        self.model = self._get_model(model_type)
    
    def _get_model(self, model_type):
        """Get model instance based on type"""
        models = {
            'naive_bayes': MultinomialNB(),
            'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
            'svm': SVC(kernel='linear', random_state=42),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }
        
        if model_type not in models:
            raise ValueError(f"Unknown model type: {model_type}")
        
        return models[model_type]
    
    def train(self, X_train, y_train):
        """Train the model"""
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            # For SVM without probability=True
            return None
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model performance
        
        Returns:
        --------
        dict
            Dictionary containing evaluation metrics
        """
        y_pred = self.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, pos_label='spam'),
            'recall': recall_score(y_test, y_pred, pos_label='spam'),
            'f1_score': f1_score(y_test, y_pred, pos_label='spam'),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred)
        }
        
        return metrics


def train_multiple_models(X_train, X_test, y_train, y_test):
    """
    Train and evaluate multiple models
    
    Parameters:
    -----------
    X_train, X_test : sparse matrix
        Feature matrices
    y_train, y_test : array-like
        Target labels
        
    Returns:
    --------
    dict
        Dictionary with model names as keys and results as values
    """
    model_types = ['naive_bayes', 'logistic_regression', 'svm', 'random_forest']
    results = {}
    
    for model_type in model_types:
        print(f"\nTraining {model_type}...")
        
        # Create and train model
        classifier = SpamClassifier(model_type)
        classifier.train(X_train, y_train)
        
        # Evaluate
        metrics = classifier.evaluate(X_test, y_test)
        
        results[model_type] = {
            'model': classifier,
            'metrics': metrics
        }
        
        # Print results
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1_score']:.4f}")
    
    return results


def plot_confusion_matrix(cm, model_name, save_path=None):
    """
    Plot confusion matrix
    
    Parameters:
    -----------
    cm : array
        Confusion matrix
    model_name : str
        Name of the model
    save_path : str, optional
        Path to save the plot
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Ham', 'Spam'], 
                yticklabels=['Ham', 'Spam'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.tight_layout()
    plt.show()


def compare_models(results):
    """
    Compare performance of multiple models
    
    Parameters:
    -----------
    results : dict
        Results from train_multiple_models
    """
    # Prepare data for comparison
    model_names = []
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    
    for model_name, result in results.items():
        metrics = result['metrics']
        model_names.append(model_name.replace('_', ' ').title())
        accuracies.append(metrics['accuracy'])
        precisions.append(metrics['precision'])
        recalls.append(metrics['recall'])
        f1_scores.append(metrics['f1_score'])
    
    # Create comparison plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(model_names))
    width = 0.2
    
    ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', color='skyblue')
    ax.bar(x - 0.5*width, precisions, width, label='Precision', color='lightgreen')
    ax.bar(x + 0.5*width, recalls, width, label='Recall', color='lightcoral')
    ax.bar(x + 1.5*width, f1_scores, width, label='F1 Score', color='gold')
    
    ax.set_xlabel('Models')
    ax.set_ylabel('Scores')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0.9, 1.0])
    
    plt.tight_layout()
    plt.show()
    
    # Print summary table
    print("\n" + "="*80)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*80)
    print(f"{'Model':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1 Score':<12}")
    print("-"*80)
    
    for i, model_name in enumerate(model_names):
        print(f"{model_name:<25} {accuracies[i]:<12.4f} {precisions[i]:<12.4f} "
              f"{recalls[i]:<12.4f} {f1_scores[i]:<12.4f}")
    print("="*80)


if __name__ == "__main__":
    print("Model Training Module")
    print("This module is designed to be imported and used with actual data.")
    print("See spam_detector.py for complete usage example.")

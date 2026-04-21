"""
Reusable utility functions for model training and evaluation
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    ConfusionMatrixDisplay,
    recall_score, 
    f1_score, 
    roc_auc_score, 
    roc_curve
)
import pandas as pd
import numpy as np


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluate a trained model and print metrics.
    
    Parameters:
    -----------
    model : trained sklearn model
    X_test : array-like, test features
    y_test : array-like, test labels
    model_name : str, name of the model for printing
    
    Returns:
    --------
    dict : dictionary containing recall, f1, and roc_auc scores
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    
    print(f"\n{'='*50}")
    print(f"{model_name} Results")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred))
    print(f"Recall:   {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"ROC-AUC:  {roc_auc:.4f}")
    
    return {
        'model_name': model_name,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc
    }


def plot_confusion_matrix(model, X_test, y_test, model_name="Model"):
    """
    Plot confusion matrix for a trained model.
    """
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=['No Churn', 'Churn']).plot(ax=ax, cmap='Blues')
    ax.set_title(f'Confusion Matrix — {model_name}')
    plt.tight_layout()
    plt.show()


def plot_roc_curve(model, X_test, y_test, model_name="Model"):
    """
    Plot ROC curve for a trained model.
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], '--', color='gray', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve — {model_name}')
    plt.legend()
    plt.tight_layout()
    plt.show()


def compare_models(results_list):
    """
    Create comparison DataFrame from multiple model evaluation results.
    
    Parameters:
    -----------
    results_list : list of dicts from evaluate_model()
    
    Returns:
    --------
    pandas.DataFrame : comparison table
    """
    df = pd.DataFrame(results_list)
    df = df.set_index('model_name')
    return df.round(4)
"""
Utility functions for Lung Cancer Detection project
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, roc_auc_score

def plot_confusion_matrix(y_true, y_pred, labels=None, title='Confusion Matrix'):
    """
    Plot a confusion matrix
    
    Parameters:
    y_true: True labels
    y_pred: Predicted labels
    labels: Class labels
    title: Plot title
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels or ['No Cancer', 'Cancer'],
                yticklabels=labels or ['No Cancer', 'Cancer'])
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    return plt

def evaluate_model(model, X_test, y_test, model_name='Model'):
    """
    Evaluate a model and print metrics
    
    Parameters:
    model: Trained model
    X_test: Test features
    y_test: Test labels
    model_name: Name of the model for display
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    print(f"\n{model_name} Evaluation:")
    print("=" * 50)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    
    if y_prob is not None:
        print(f"ROC AUC: {roc_auc_score(y_test, y_prob):.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, 
                               target_names=['No Cancer', 'Cancer']))
    
    return y_pred, y_prob

def save_model_results(model, X_test, y_test, model_name, save_path='../reports/'):
    """
    Save model evaluation results and plots
    
    Parameters:
    model: Trained model
    X_test: Test features
    y_test: Test labels
    model_name: Name of the model
    save_path: Path to save results
    """
    import os
    os.makedirs(save_path, exist_ok=True)
    
    y_pred, y_prob = evaluate_model(model, X_test, y_test, model_name)
    
    # Save confusion matrix
    plt = plot_confusion_matrix(y_test, y_pred, title=f'{model_name} - Confusion Matrix')
    plt.savefig(f'{save_path}{model_name.lower().replace(" ", "_")}_confusion_matrix.png')
    plt.close()
    
    # Save classification report to file
    report = classification_report(y_test, y_pred, target_names=['No Cancer', 'Cancer'])
    with open(f'{save_path}{model_name.lower().replace(" ", "_")}_report.txt', 'w') as f:
        f.write(f"{model_name} Classification Report\n")
        f.write("=" * 50 + "\n")
        f.write(report)

def load_dataset_info(filepath):
    """
    Load and return basic information about the dataset
    
    Parameters:
    filepath: Path to the dataset CSV file
    
    Returns:
    dict: Dataset information
    """
    df = pd.read_csv(filepath)
    
    info = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'target_distribution': df.iloc[:, -1].value_counts().to_dict() if len(df.columns) > 0 else {}
    }
    
    return info

def print_dataset_info(info):
    """
    Print dataset information in a formatted way
    
    Parameters:
    info: Dataset information dictionary
    """
    print("Dataset Information:")
    print("=" * 50)
    print(f"Shape: {info['shape']}")
    print(f"Number of features: {len(info['columns']) - 1}")  # excluding target
    print(f"Number of samples: {info['shape'][0]}")
    
    print("\nMissing Values:")
    for col, count in info['missing_values'].items():
        if count > 0:
            print(f"  {col}: {count}")
    
    if info['missing_values'] and all(count == 0 for count in info['missing_values'].values()):
        print("  No missing values found")
    
    print("\nTarget Distribution:")
    for label, count in info['target_distribution'].items():
        percentage = (count / info['shape'][0]) * 100
        print(f"  {label}: {count} ({percentage:.1f}%)")

if __name__ == "__main__":
    # Example usage
    print("Utility functions for Lung Cancer Detection project")

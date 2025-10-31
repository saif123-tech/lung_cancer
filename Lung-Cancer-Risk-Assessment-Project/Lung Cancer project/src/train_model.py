"""
Lung Cancer Detection Model Training
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# Libraries for Modelling & Evaluations
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

import joblib
import os

# Import preprocessing function
from preprocessing import preprocess_data

# Displaying maximum columns
pd.set_option('max_colwidth', 800)
pd.set_option('display.max_columns', None)

# Importing Warnings Filter
from warnings import simplefilter
simplefilter(action='ignore', category=FutureWarning)

# Setting style for plots
sns.set(style="darkgrid")

def main():
    print("Starting Lung Cancer Detection Model Training...")
    
    # Load and preprocess data
    print("Loading and preprocessing dataset...")
    X, y, scaler = preprocess_data('data/survey_lung_cancer.csv')
    
    print(f"Dataset shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")
    print(f"Positive cases: {y.sum()} ({y.sum()/len(y)*100:.2f}%)")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Testing set: {X_test.shape}")
    
    # 11. MODEL BUILDING
    print("\nModel building...")
    
    # Test multiple classifiers
    models = [
        ('Logistic Regression', LogisticRegression(max_iter=1000)),
        ('Decision Tree', DecisionTreeClassifier(random_state=42)),
        ('Random Forest', RandomForestClassifier(random_state=42)),
        ('Gradient Boosting', GradientBoostingClassifier(random_state=42)),
        ('SVM', SVC(probability=True, random_state=42)),
        ('K-Nearest Neighbors', KNeighborsClassifier()),
        ('Gaussian Naive Bayes', GaussianNB())
    ]
    
    results = []
    
    print("Testing multiple classifiers...")
    for name, model in models:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None
        
        results.append({
            'Model': name,
            'Accuracy': accuracy,
            'ROC AUC': roc_auc
        })
        
        if roc_auc is not None:
            print(f"{name}: Accuracy={accuracy:.4f}, ROC AUC={roc_auc:.4f}")
        else:
            print(f"{name}: Accuracy={accuracy:.4f}, ROC AUC=N/A")
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    print(f"\nModel comparison:\n{results_df}")
    
    # Train best model (Random Forest) with optimized parameters
    print("\nTraining Random Forest with optimized parameters...")
    
    # Hyperparameter tuning for Random Forest
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
    
    # Train final model with best parameters
    best_rf = grid_search.best_estimator_
    best_rf.fit(X_train, y_train)
    
    # Make predictions
    y_pred = best_rf.predict(X_test)
    y_prob = best_rf.predict_proba(X_test)[:, 1]
    
    # Evaluate model
    train_accuracy = best_rf.score(X_train, y_train)
    test_accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    print(f"\nFinal Model Evaluation:")
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Testing Accuracy: {test_accuracy:.4f}")
    print(f"ROC AUC Score: {roc_auc:.4f}")
    print(f"Classification Report:\n{classification_report(y_test, y_pred)}")
    
    # Plot confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Cancer', 'Cancer'],
                yticklabels=['No Cancer', 'Cancer'])
    plt.title('Confusion Matrix - Lung Cancer Detection')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('./reports/confusion_matrix.png')
    plt.close()
    
    # Plot ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Lung Cancer Detection')
    plt.legend()
    plt.tight_layout()
    plt.savefig('./reports/roc_curve.png')
    plt.close()
    
    # Save the model and feature names
    joblib.dump(best_rf, './models/lung_cancer_model.pkl')
    joblib.dump(list(X.columns), './models/feature_names.pkl')
    joblib.dump(scaler, './models/scaler.pkl')
    
    print(f"\nModel saved to './models/lung_cancer_model.pkl'")
    print(f"Feature names saved to './models/feature_names.pkl'")
    print(f"Scaler saved to './models/scaler.pkl'")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\nTop 10 Most Important Features:")
    print(feature_importance.head(10))
    
    # Plot feature importance
    plt.figure(figsize=(10, 8))
    sns.barplot(x='importance', y='feature', data=feature_importance.head(10))
    plt.title('Top 10 Feature Importance - Lung Cancer Detection')
    plt.tight_layout()
    plt.savefig('./reports/feature_importance.png')
    plt.close()
    
    print("\nLung Cancer Detection Model Training completed successfully!")

if __name__ == "__main__":
    main()

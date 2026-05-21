import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def get_models() -> dict:
    return {
        'decision_tree': DecisionTreeClassifier(random_state=42, class_weight='balanced'),
        'svc': SVC(probability=True, random_state=42, class_weight='balanced'),
        'random_forest': RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42, class_weight='balanced'),
        'logistic_regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    }

def train_and_evaluate(X_train_aug: pd.DataFrame, y_train_aug: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, n_splits: int = 5) -> dict:
    print("Starting training and model evaluation...")
    models = get_models()
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    results = {}
    best_model_name = None
    best_f1_score = -1
    best_model_instance = None
    
    os.makedirs('saved_models', exist_ok=True)
    os.makedirs('data/saved_evaluations', exist_ok=True)
    
    for name, model in models.items():
        print(f"\nProcessing {name} model")
        
        cv_scores = cross_validate(model, X_train_aug, y_train_aug, cv=cv, 
                                   scoring=['accuracy', 'precision', 'recall', 'f1'])
        
        model.fit(X_train_aug, y_train_aug)
        
        y_pred = model.predict(X_test)
        
        test_accuracy = accuracy_score(y_test, y_pred)
        test_precision = precision_score(y_test, y_pred, zero_division=0)
        test_recall = recall_score(y_test, y_pred, zero_division=0)
        test_f1 = f1_score(y_test, y_pred, zero_division=0)
        
        results[name] = {
            'cv_mean_accuracy': float(np.mean(cv_scores['test_accuracy'])),
            'cv_mean_f1': float(np.mean(cv_scores['test_f1'])),
            'test_accuracy': float(test_accuracy),
            'test_precision': float(test_precision),
            'test_recall': float(test_recall),
            'test_f1': float(test_f1)
        }
        
        with open(f'data/saved_evaluations/{name}.json', 'w') as f:
            json.dump(results[name], f, indent=4)
            
        print(f"[{name}] Test F1-Score: {test_f1:.4f}")
        
        if test_f1 > best_f1_score:
            best_f1_score = test_f1
            best_model_name = name
            best_model_instance = model

    best_model_path = f'saved_models/best_model_{best_model_name}.pkl'
    joblib.dump(best_model_instance, best_model_path)
    
    print(f"Best Model: {best_model_name.upper()} with {best_f1_score:.4f} F1-Score")
    print(f"Model saved at: {best_model_path}")
    
    return results
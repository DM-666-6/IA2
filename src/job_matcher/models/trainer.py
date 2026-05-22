import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix
)

def get_models() -> dict:
    return {
        'decision_tree': DecisionTreeClassifier(random_state=42, class_weight='balanced'),
        'svc': SVC(probability=True, random_state=42, class_weight='balanced'),
        'random_forest': RandomForestClassifier(n_estimators=400, max_depth=15, random_state=42, class_weight='balanced'),
        'logistic_regression': LogisticRegression(max_iter=1500, random_state=42, class_weight='balanced')
    }

_ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent

def train_and_evaluate(X_train_aug: pd.DataFrame, y_train_aug: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, n_splits: int = 5) -> dict:
    print("Starting training and model evaluation...")
    models = get_models()
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    results = {}
    best_model_name = None
    best_f1_score = -1
    best_model_instance = None
    
    saved_models_dir = _ROOT_DIR / "saved_models"
    saved_evaluations_dir = _ROOT_DIR / "data" / "saved_evaluations"
    saved_models_dir.mkdir(parents=True, exist_ok=True)
    saved_evaluations_dir.mkdir(parents=True, exist_ok=True)
    
    for name, model in models.items():
        print(f"\nProcessing {name} model")
        
        cv_scores = cross_validate(model, X_train_aug, y_train_aug, cv=cv, 
                                   scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'])
        
        best_threshold = 0.5
        if name in ['svc', 'random_forest', 'logistic_regression']:
            try:
                oof_proba = cross_val_predict(model, X_train_aug, y_train_aug, cv=cv, method='predict_proba')[:, 1]
                best_train_f1 = -1
                for t in np.linspace(0.2, 0.8, 61):
                    oof_pred = (oof_proba >= t).astype(int)
                    score = f1_score(y_train_aug, oof_pred, zero_division=0)
                    if score > best_train_f1:
                        best_train_f1 = score
                        best_threshold = float(t)
                print(f"[{name}] Oof Decision Threshold Optimized to: {best_threshold:.2f}")
            except Exception:
                best_threshold = 0.5
        
        model.fit(X_train_aug, y_train_aug)
        
        if name in ['svc', 'random_forest', 'logistic_regression']:
            y_proba = model.predict_proba(X_test)[:, 1]
            y_pred = (y_proba >= best_threshold).astype(int)
            test_roc_auc = roc_auc_score(y_test, y_proba)
        else:
            y_pred = model.predict(X_test)
            test_roc_auc = roc_auc_score(y_test, y_pred)
            
        test_accuracy = accuracy_score(y_test, y_pred)
        test_precision = precision_score(y_test, y_pred, zero_division=0)
        test_recall = recall_score(y_test, y_pred, zero_division=0)
        test_f1 = f1_score(y_test, y_pred, zero_division=0)
        
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        results[name] = {
            'cv_mean_accuracy': float(np.mean(cv_scores['test_accuracy'])),
            'cv_std_accuracy': float(np.std(cv_scores['test_accuracy'])),
            'cv_mean_precision': float(np.mean(cv_scores['test_precision'])),
            'cv_mean_recall': float(np.mean(cv_scores['test_recall'])),
            'cv_mean_f1': float(np.mean(cv_scores['test_f1'])),
            'cv_std_f1': float(np.std(cv_scores['test_f1'])),
            'cv_mean_roc_auc': float(np.mean(cv_scores['test_roc_auc'])),
            'test_accuracy': float(test_accuracy),
            'test_precision': float(test_precision),
            'test_recall': float(test_recall),
            'test_f1': float(test_f1),
            'test_roc_auc': float(test_roc_auc),
            'optimized_threshold': float(best_threshold),
            'confusion_matrix': cm.tolist(),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp)
        }
        
        with open(saved_evaluations_dir / f"{name}.json", 'w') as f:
            json.dump(results[name], f, indent=4)
            
        print(f"[{name}] Test F1-Score: {test_f1:.4f} | ROC AUC: {test_roc_auc:.4f} (Limiar: {best_threshold:.2f})")
        
        if test_f1 > best_f1_score:
            best_f1_score = test_f1
            best_model_name = name
            best_model_instance = model

    best_model_path = saved_models_dir / f"best_model_{best_model_name}.pkl"
    joblib.dump(best_model_instance, best_model_path)
    
    print(f"\nBest Model: {best_model_name.upper()} with {best_f1_score:.4f} F1-Score")
    print(f"Model saved at: {best_model_path}")
    
    return results
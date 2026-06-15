import os
import logging
import joblib
import json
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import generate_mock_water_dataset, MODEL_FILE, PREPROCESSOR_FILE

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_and_evaluate():
    """Run the entire ML pipeline: load data, preprocess, train, evaluate, and save best model."""
    logging.info("Starting ML Pipeline...")
    
    # 1. Provide Mock dataset if missing
    df = generate_mock_water_dataset("data/water_potability.csv", n_samples=3000)
    
    # 2. Split Data
    X = df.drop(columns=['Potability'])
    y = df['Potability']
    feature_names = X.columns.tolist()
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 3. Preprocessing
    logging.info("Building preprocessing pipeline...")
    preprocessor = Pipeline([
        ('imputer', KNNImputer(n_neighbors=5)),
        ('scaler', StandardScaler())
    ])
    
    # Fit and transform
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Save preprocessor
    os.makedirs(os.path.dirname(PREPROCESSOR_FILE), exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_FILE)
    logging.info(f"Saved preprocessor to {PREPROCESSOR_FILE}")
    
    # 4. Define Models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42),
        'SVM': SVC(probability=True, random_state=42)
    }
    
    best_f1 = 0
    best_model_name = ""
    best_model = None
    results = {}
    comparison_data = []
    
    logging.info("Training models: Logistic Regression, Random Forest, SVM...")
    # 5. Train and compare models
    import time
    for name, model in models.items():
        logging.info(f"Training {name}...")
        
        start_time = time.time()
        model.fit(X_train_processed, y_train)
        train_time = time.time() - start_time
        
        y_pred = model.predict(X_test_processed)
        y_prob = model.predict_proba(X_test_processed)[:, 1] if hasattr(model, 'predict_proba') else None
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred)
        roc = roc_auc_score(y_test, y_prob) if y_prob is not None else 0.0
        
        results[name] = {"Accuracy": acc, "F1-Score": f1, "ROC-AUC": roc}
        
        comparison_data.append({
            'model_name': name,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'roc_auc': roc,
            'train_time': train_time
        })
        
        logging.info(f"{name} trained. Accuracy: {acc:.4f}, F1: {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model

    logging.info(f"Best model based on F1-Score: {best_model_name} (F1: {best_f1:.4f})")
    
    # Save comparison data for the Dashboard
    pd.DataFrame(comparison_data).to_csv("models/model_comparison.csv", index=False)
    logging.info("Saved model comparison data to models/model_comparison.csv")
    
    # Save the best model
    # We will wrap it in a custom dictionary structure to save feature names and model name
    model_data = {
        'model': best_model,
        'model_name': best_model_name,
        'feature_names': feature_names
    }
    
    joblib.dump(model_data, MODEL_FILE)
    logging.info(f"Saved best model to {MODEL_FILE}")
    
    with open("models/metrics.json", "w") as f:
        json.dump(results, f, indent=4)
        
    logging.info("Pipeline complete.")

if __name__ == "__main__":
    train_and_evaluate()

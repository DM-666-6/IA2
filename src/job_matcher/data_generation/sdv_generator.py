import pandas as pd
from sdv.single_table import GaussianCopulaSynthesizer
from sdv.metadata import SingleTableMetadata
import joblib
import os

def generate_and_save_synthetic_data(X_train: pd.DataFrame, y_train: pd.Series, num_samples: int = 1000) -> pd.DataFrame:
    
    train_data = X_train.copy()
    train_data['best_match'] = y_train
    
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(train_data)
    
    synthesizer = GaussianCopulaSynthesizer(metadata)
    synthesizer.fit(train_data)
    
    synthetic_data = synthesizer.sample(num_rows=num_samples)
    
    os.makedirs('saved_synthesizers', exist_ok=True)
    os.makedirs('data/synthetic', exist_ok=True)
    
    joblib.dump(synthesizer, 'saved_synthesizers/gaussian_copula.pkl')
    
    synthetic_data.to_csv('data/synthetic/synthetic_data.csv', index=False)
    
    print(f"Sucess: {num_samples} lines generated and saved in 'data/synthetic/synthetic_data.csv'.")
    print("Sintetizer saved in 'saved_synthesizers/gaussian_copula.pkl'.")
    
    return synthetic_data

def augment_train_data(X_train: pd.DataFrame, y_train: pd.Series, synthetic_data: pd.DataFrame):
    if synthetic_data is None or synthetic_data.empty or 'best_match' not in synthetic_data.columns:
        return X_train, y_train
        
    y_synth = synthetic_data['best_match']
    X_synth = synthetic_data.drop(columns=['best_match'])
    
    X_train_augmented = pd.concat([X_train, X_synth], ignore_index=True)
    y_train_augmented = pd.concat([y_train, y_synth], ignore_index=True)
    
    return X_train_augmented, y_train_augmented
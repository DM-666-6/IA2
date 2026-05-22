import pandas as pd
from sdv.single_table import GaussianCopulaSynthesizer
from sdv.metadata import SingleTableMetadata
import joblib
from pathlib import Path
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

_ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent

def generate_and_save_synthetic_data(X_train: pd.DataFrame, y_train: pd.Series, num_samples: int = 1000) -> pd.DataFrame:
    saved_synth_dir = _ROOT_DIR / "saved_synthesizers"
    synthetic_data_dir = _ROOT_DIR / "data" / "synthetic"
    saved_synth_dir.mkdir(parents=True, exist_ok=True)
    synthetic_data_dir.mkdir(parents=True, exist_ok=True)

    if num_samples <= 0:
        empty_df = pd.DataFrame(columns=list(X_train.columns) + ['best_match'])
        empty_df.to_csv(synthetic_data_dir / "synthetic_data.csv", index=False)
        return empty_df

    train_data = X_train.copy()
    train_data['best_match'] = y_train
    
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(train_data)
    
    synthesizer = GaussianCopulaSynthesizer(metadata)
    synthesizer.fit(train_data)
    
    synthetic_data = synthesizer.sample(num_rows=num_samples)
    
    joblib.dump(synthesizer, saved_synth_dir / "gaussian_copula.pkl")
    synthetic_data.to_csv(synthetic_data_dir / "synthetic_data.csv", index=False)
    
    print(f"Sucess: {num_samples} lines generated and saved in '{synthetic_data_dir / 'synthetic_data.csv'}'.")
    print(f"Synthesizer saved in '{saved_synth_dir / 'gaussian_copula.pkl'}'.")
    
    return synthetic_data

def augment_train_data(X_train: pd.DataFrame, y_train: pd.Series, synthetic_data: pd.DataFrame):
    if synthetic_data is None or synthetic_data.empty or 'best_match' not in synthetic_data.columns:
        return X_train, y_train
        
    y_synth = synthetic_data['best_match']
    X_synth = synthetic_data.drop(columns=['best_match'])
    
    X_train_augmented = pd.concat([X_train, X_synth], ignore_index=True)
    y_train_augmented = pd.concat([y_train, y_synth], ignore_index=True)
    
    return X_train_augmented, y_train_augmented
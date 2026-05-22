import os
from src.job_matcher.data_handling.loader import load
from src.job_matcher.data_handling.preprocessor import preprocess, prepare_data
from src.job_matcher.data_generation.sdv_generator import generate_and_save_synthetic_data, augment_train_data
from src.job_matcher.models.trainer import train_and_evaluate

def main():

    print("\nLoading the dataset...")
    dataset_path = 'job_applicant_dataset.csv' 
    df = load(dataset_path)
    
    print("\nApplying pre-processing and TF-IDF vectorization...")
    target, features = preprocess(df)
    
    X_train, X_test, y_train, y_test = prepare_data(target, features)
    print(f"Divided data: {len(X_train)} training lines, {len(X_test)} real test lines.")

    print("\n[Generating synthetic data for training purposes...")
    synthetic_data = generate_and_save_synthetic_data(X_train, y_train, num_samples=1500)
    
    X_train_aug, y_train_aug = augment_train_data(X_train, y_train, synthetic_data)
    print(f"The training dataset went from {len(X_train)} to {len(X_train_aug)} lines.")

    print("\nInicializing Training, (K-Fold) and tests...")
    results = train_and_evaluate(X_train_aug, y_train_aug, X_test, y_test)

if __name__ == "__main__":
    main()
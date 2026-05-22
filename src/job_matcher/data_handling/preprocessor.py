import pandas as pd
import re
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import paired_cosine_distances

MODELS_DIR = Path(__file__).resolve().parent.parent.parent.parent / "models"

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess(df: pd.DataFrame):
    data = df.copy()
    
    cols = ['Job Applicant Name', 'Age', 'Gender', 'Race', 'Ethnicity']
    data = data.drop(columns=[c for c in cols if c in data.columns])
    data = data.dropna(subset=['Resume', 'Job Description', 'Best Match'])
    
    data = data.reset_index(drop=True)
    
    data['clean_resume'] = data['Resume'].apply(clean_text)
    data['clean_job_description'] = data['Job Description'].apply(clean_text)
    
    vectorizer = TfidfVectorizer(stop_words='english', max_features=200)
    list_resumes = data['clean_resume'].tolist() + data['clean_job_description'].tolist()
    vectorizer.fit(list_resumes)
    
    vecs_resumes = vectorizer.transform(data['clean_resume'])
    vecs_jobs = vectorizer.transform(data['clean_job_description'])
    
    
    data['similarity_score'] = 1 - paired_cosine_distances(vecs_resumes, vecs_jobs)
    
    tfidf_df = pd.DataFrame(vecs_resumes.toarray(), columns=[f"kw_{i}" for i in range(vecs_resumes.shape[1])])
    data = pd.concat([data, tfidf_df], axis=1)
    
    data = data.drop(columns=['Resume', 'Job Description', 'clean_resume', 'clean_job_description'])
    data = data.rename(columns={'Job Roles': 'job_roles', 'Best Match':'best_match'})
    
    if 'job_roles' in data.columns:
        data['job_roles'] = data['job_roles'].str.lower().str.replace(' ', '_')
        data = pd.get_dummies(data, columns=['job_roles'], drop_first=True, dtype=int)
<<<<<<< HEAD
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.pkl")
    data.to_csv(MODELS_DIR / "processed_data.csv", index=False)
=======
        
    joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
    data.to_csv('processed_data.csv', index=False)
    
>>>>>>> 8763332a0ce8da76dda41ced17a6370c2a52e9ca
    target = data['best_match']
    features = data.drop(columns=['best_match'])

    return target, features

def prepare_data(target: pd.Series, features: pd.DataFrame, test_size: float = 0.2, random_state: int = 42): 
    return train_test_split(features, target, test_size=test_size, random_state=random_state, stratify=target)
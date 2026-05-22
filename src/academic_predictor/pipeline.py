import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from job_matcher.data_handling.preprocessor import clean_text
from job_matcher.data_handling.loader import load
import json
ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT / "models"
SAVED_MODELS_DIR = ROOT / "saved_models"
DATA_PATH = ROOT / "job_applicant_dataset.csv"

_vectorizer = None
_model = None
_dataset = None
_model_feature_names = None

PREDEFINED_JOB_ROLES = sorted([
    "Accountant", "AI Researcher", "AI Specialist", "Architect",
    "Biomedical Engineer", "Business Analyst", "Chef", "Civil Engineer",
    "Cloud Architect", "Construction Manager", "Content Writer",
    "Creative Director", "Customer Service Representative",
    "Cybersecurity Analyst", "Data Analyst", "Database Administrator",
    "Dentist", "Electrician", "Environmental Scientist", "Event Planner",
    "Financial Analyst", "Fitness Coach", "Graphic Designer",
    "HR Specialist", "Journalist", "Lawyer", "Legal Consultant",
    "Machine Learning Engineer", "Marketing Manager", "Mechanical Engineer",
    "Nurse", "Operations Manager", "Personal Trainer", "Pharmacist",
    "Physician", "Pilot", "Product Manager", "Psychologist",
    "Research Scientist", "Robotics Engineer", "Sales Representative",
    "SEO Specialist", "Social Worker", "Software Engineer",
    "Supply Chain Manager", "Systems Analyst", "Teacher", "Urban Planner",
    "UX Designer", "Veterinarian", "Web Developer",
])

PREDEFINED_JOB_ROLES_LOWER = [r.lower().replace(" ", "_") for r in PREDEFINED_JOB_ROLES]


def _load_vectorizer():
    global _vectorizer
    if _vectorizer is not None:
        return _vectorizer
    for path in [ROOT / "tfidf_vectorizer.pkl", MODELS_DIR / "tfidf_vectorizer.pkl"]:
        if path.exists():
            _vectorizer = joblib.load(path)
            break
    if _vectorizer is None:
        _vectorizer = TfidfVectorizer(stop_words="english", max_features=200)
    return _vectorizer


def _load_model():
    global _model
    if _model is not None:
        return _model
    rf_path = SAVED_MODELS_DIR / "best_model_random_forest.pkl"
    if rf_path.exists():
        _model = joblib.load(rf_path)
    else:
        best_paths = sorted(SAVED_MODELS_DIR.glob("best_model_*.pkl"))
        if best_paths:
            _model = joblib.load(best_paths[0])
    return _model


def _get_model_feature_names():
    global _model_feature_names
    if _model_feature_names is not None:
        return _model_feature_names
    model = _load_model()
    if model is not None and hasattr(model, "feature_names_in_"):
        _model_feature_names = list(model.feature_names_in_)
    return _model_feature_names


def _load_dataset():
    global _dataset
    if _dataset is not None:
        return _dataset
    _dataset = load(str(DATA_PATH))
    return _dataset


def process_text(text: str) -> str:
    return clean_text(text)


def compute_similarity(resume: str, job_description: str) -> float:
    cleaned_resume = clean_text(resume)
    cleaned_jd = clean_text(job_description)
    vectorizer = _load_vectorizer()

    if not hasattr(vectorizer, "vocabulary_"):
        vectorizer.fit([cleaned_resume, cleaned_jd])

    vecs = vectorizer.transform([cleaned_resume, cleaned_jd])
    similarity = cosine_similarity(vecs[0:1], vecs[1:2])[0][0]
    return float(similarity)


def _build_feature_row(resume: str, job_description: str, job_role: str) -> pd.DataFrame:
    cleaned_resume = clean_text(resume)
    cleaned_jd = clean_text(job_description)
    vectorizer = _load_vectorizer()

    if not hasattr(vectorizer, "vocabulary_"):
        vectorizer.fit([cleaned_resume, cleaned_jd])

    resume_vec = vectorizer.transform([cleaned_resume])
    jd_vec = vectorizer.transform([cleaned_jd])

    similarity = cosine_similarity(resume_vec, jd_vec)[0][0]

    overlap_array = (resume_vec.toarray() * jd_vec.toarray())[0]
    
    role_key = job_role.lower().replace(" ", "_")
    role_onehot = {f"job_roles_{r}": 1 if r == role_key else 0
                   for r in PREDEFINED_JOB_ROLES_LOWER
                   if r != PREDEFINED_JOB_ROLES_LOWER[0]}

    row = {"similarity_score": similarity}
    
    for i, val in enumerate(overlap_array):
        row[f"match_kw_{i}"] = val
        
    row.update(role_onehot)

    df = pd.DataFrame([row])

    expected_cols = _get_model_feature_names()
    if expected_cols:
        df = df.reindex(columns=expected_cols, fill_value=0)
    return df


def predict_candidate(job_role: str, resume: str, job_description: str) -> dict:
    model = _load_model()
    if model is None:
        return {"error": "No trained model found. Run run_training.py first."}

    features = _build_feature_row(resume, job_description, job_role)
    proba = model.predict_proba(features)[0]
    
    sim_score = float(features["similarity_score"].iloc[0])
    pred = 1 if proba[1] >= 0.50 else 0
    if sim_score < 0.15:
        pred = 0
    confidence = float(proba[pred])

    return {
        "job_role": job_role,
        "prediction": pred,
        "confidence": confidence,
        "probability_match": float(proba[1]),
        "probability_no_match": float(proba[0]),
        "similarity_score": sim_score,
        "threshold_used": "(50% ML + 15% NLP)"
    }


def rank_candidates(job_description: str) -> pd.DataFrame:
    df = _load_dataset()
    cleaned_jd = clean_text(job_description)
    cleaned_resumes = df["Resume"].apply(clean_text)

    vectorizer = _load_vectorizer()

    if not hasattr(vectorizer, "vocabulary_"):
        vectorizer.fit(cleaned_resumes.tolist() + [cleaned_jd])

    resume_vecs = vectorizer.transform(cleaned_resumes)
    jd_vec = vectorizer.transform([cleaned_jd])

    similarities = cosine_similarity(resume_vecs, jd_vec).flatten()

    result = df[["Job Applicant Name", "Job Roles"]].copy()
    result["Match Score"] = similarities
    result = result.sort_values("Match Score", ascending=False).reset_index(drop=True)
    result.index = range(1, len(result) + 1)
    result.index.name = "Rank"
    return result


def predict_match(resume: str, job_description: str) -> dict:
    similarity = compute_similarity(resume, job_description)
    cleaned_resume = clean_text(resume)
    cleaned_jd = clean_text(job_description)

    result = {
        "similarity_score": similarity,
        "cleaned_resume": cleaned_resume,
        "cleaned_job_description": cleaned_jd,
    }

    model = _load_model()
    if model is not None:
        result["model_available"] = True
    else:
        result["model_available"] = False

    return result

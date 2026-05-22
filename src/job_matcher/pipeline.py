import json
import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

import sys

_SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_SRC))

from job_matcher.data_handling.preprocessor import clean_text
from job_matcher.data_handling.loader import load

ROOT = _SRC.parent
MODELS_DIR = ROOT / "models"
SAVED_MODELS_DIR = ROOT / "saved_models"
DATA_PATH = ROOT / "job_applicant_dataset.csv"

_vectorizer = None
_model = None
_model_name = None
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
    for path in [MODELS_DIR / "tfidf_vectorizer.pkl", ROOT / "tfidf_vectorizer.pkl"]:
        if path.exists():
            _vectorizer = joblib.load(path)
            break
    return _vectorizer


def _load_model():
    global _model, _model_name
    if _model is not None:
        return _model
    best_paths = list(SAVED_MODELS_DIR.glob("best_model_*.pkl"))
    if best_paths:
        best_paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        _model = joblib.load(best_paths[0])
        _model_name = best_paths[0].stem.replace("best_model_", "")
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

    if vectorizer is None:
        return 0.0

    vecs = vectorizer.transform([cleaned_resume, cleaned_jd])
    similarity = cosine_similarity(vecs[0:1], vecs[1:2])[0][0]
    return float(similarity)


def _build_feature_row(resume: str, job_description: str, job_role: str) -> pd.DataFrame | None:
    cleaned_resume = clean_text(resume)
    cleaned_jd = clean_text(job_description)
    vectorizer = _load_vectorizer()

    if vectorizer is None:
        return None

    resume_vec = vectorizer.transform([cleaned_resume])
    jd_vec = vectorizer.transform([cleaned_jd])

    similarity = cosine_similarity(resume_vec, jd_vec)[0][0]

    overlap_array = (resume_vec.toarray() * jd_vec.toarray())[0]
    
    role_key = job_role.lower().replace(" ", "_")
    role_onehot = {f"job_roles_{r}": 1 if r == role_key else 0
                   for r in PREDEFINED_JOB_ROLES_LOWER}

    row = {"similarity_score": similarity}
    
    for i, val in enumerate(overlap_array):
        row[f"match_kw_{i}"] = val
        
    row.update(role_onehot)

    df = pd.DataFrame([row])

    expected_cols = _get_model_feature_names()
    if expected_cols:
        df = df.reindex(columns=expected_cols, fill_value=0)
    return df


def _load_threshold() -> float:
    global _model_name
    if _model_name is None:
        return 0.50
    eval_path = ROOT / "data" / "saved_evaluations" / f"{_model_name}.json"
    if eval_path.exists():
        with open(eval_path) as f:
            data = json.load(f)
        return float(data.get("optimized_threshold", 0.50))
    return 0.50


def predict_candidate(job_role: str, resume: str, job_description: str) -> dict:
    model = _load_model()
    if model is None:
        return {"error": "No trained model found. Run run_training.py first."}

    features = _build_feature_row(resume, job_description, job_role)
    if features is None:
        return {"error": "No trained vectorizer found. Run run_training.py first."}
    proba = model.predict_proba(features)[0]
    
    ml_threshold = _load_threshold()
    sim_score = float(features["similarity_score"].iloc[0])
    pred = 1 if proba[1] >= ml_threshold else 0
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
        "threshold_used": f"({ml_threshold:.0%} ML + 15% NLP)"
    }


def rank_candidates(job_description: str) -> pd.DataFrame | None:
    df = _load_dataset()
    cleaned_jd = clean_text(job_description)
    cleaned_resumes = df["Resume"].apply(clean_text)

    vectorizer = _load_vectorizer()

    if vectorizer is None:
        return None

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

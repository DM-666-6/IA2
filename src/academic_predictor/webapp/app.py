import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from job_matcher.data_handling.loader import load
from job_matcher.data_handling.preprocessor import clean_text

DATA_PATH = Path(__file__).resolve().parent.parent.parent.parent / "job_applicant_dataset.csv"


def rank_candidates(job_description: str, df: pd.DataFrame) -> pd.DataFrame:
    cleaned_jd = clean_text(job_description)
    cleaned_resumes = df["Resume"].apply(clean_text)

    vectorizer = TfidfVectorizer(stop_words="english", max_features=1000)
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


def main():
    st.set_page_config(page_title="Job Matcher", layout="wide")

    st.title("Job Candidate Matcher")
    st.markdown("Rank candidates from the dataset by fit for any job description.")

    df = load(str(DATA_PATH))

    job_desc = st.text_area(
        "Job Description",
        height=200,
        placeholder="Paste the job description here...",
    )

    if st.button("Find Best Candidates", type="primary"):
        if not job_desc.strip():
            st.warning("Please enter a job description.")
            return

        with st.spinner("Ranking candidates..."):
            results = rank_candidates(job_desc, df)

        st.success(f"Found {len(results)} candidates — showing top 10")

        top = results.head(10)
        st.dataframe(top, use_container_width=True)

        st.subheader("Best Match")
        best = results.iloc[0]
        st.info(
            f"**{best['Job Applicant Name']}** — "
            f"Role: {best['Job Roles']} — "
            f"Score: {best['Match Score']:.3f}"
        )


if __name__ == "__main__":
    main()

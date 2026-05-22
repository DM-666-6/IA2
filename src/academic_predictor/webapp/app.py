import streamlit as st
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_predictor.pipeline import (
    predict_candidate,
    PREDEFINED_JOB_ROLES,
)


def main():
    st.set_page_config(page_title="Job Matcher", layout="wide")

    st.title("Job Candidate Matcher")
    st.markdown("Analyse candidate data and determine the best person for a job offer.")

    st.subheader("Enter Candidate Information")

    with st.form("candidate_form"):
        job_role = st.selectbox("Job Role", [""] + PREDEFINED_JOB_ROLES)

        col_a, col_b = st.columns(2)
        with col_a:
            resume = st.text_area(
                "Resume / CV",
                height=250,
                placeholder="Paste the candidate's resume...",
            )
        with col_b:
            job_desc = st.text_area(
                "Job Description",
                height=250,
                placeholder="Paste the job description...",
            )

        submitted = st.form_submit_button("Predict Match", type="primary")

    if submitted:
        missing = []
        if not job_role: missing.append("Job Role")
        if not resume.strip(): missing.append("Resume")
        if not job_desc.strip(): missing.append("Job Description")

        if missing:
            st.warning(f"Please fill in: {', '.join(missing)}")
        else:
            with st.spinner("Running prediction through trained model..."):
                result = predict_candidate(
                    job_role=job_role, resume=resume,
                    job_description=job_desc,
                )

            if "error" in result:
                st.error(result["error"])
            else:
                st.subheader("Prediction Result")

                if result["prediction"] == 1:
                    st.success(f"The candidate is a **good match** for this position.")
                else:
                    st.error(f"The candidate is **not a good match** for this position.")

                st.progress(result["probability_match"] if result["prediction"] == 1
                            else result["probability_no_match"])

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Confidence",
                              f"{result['confidence']:.1%}")
                with col2:
                    st.metric("Match Probability",
                              f"{result['probability_match']:.1%}")
                with col3:
                    st.metric("Text Similarity",
                              f"{result['similarity_score']:.3f}")


if __name__ == "__main__":
    main()

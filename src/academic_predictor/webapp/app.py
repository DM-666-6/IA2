import streamlit as st
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_predictor.pipeline import (
    predict_candidate, rank_candidates,
    PREDEFINED_JOB_ROLES,
)


def main():
    st.set_page_config(page_title="Job Matcher", layout="wide")

    st.title("Job Candidate Matcher")
    st.markdown("Analyse candidate data and determine the best person for a job offer.")

    tab1, tab2 = st.tabs(["New Candidate", "Rank All Candidates"])

    with tab1:
        st.subheader("Enter Candidate Information")

        with st.form("candidate_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                name = st.text_input("Candidate Name")
                age = st.number_input("Age", min_value=18, max_value=65, value=30)
            with col2:
                gender = st.selectbox("Gender", ["", "Male", "Female"])
                race = st.selectbox("Race", ["", "Mongoloid/Asian", "White/Caucasian", "Negroid/Black"])
            with col3:
                ethnicity = st.selectbox("Ethnicity", [
                    "", "African", "Caribbean", "Chinese", "Dutch", "English",
                    "Ethiopian", "Filipino", "French", "German", "Ghanaian",
                    "Indian", "Irish", "Italian", "Jamaican", "Japanese",
                    "Kenyan", "Korean", "Nigerian", "Polish", "Thai",
                    "Vietnamese",
                ])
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
            if not name: missing.append("Name")
            if not gender: missing.append("Gender")
            if not race: missing.append("Race")
            if not ethnicity: missing.append("Ethnicity")
            if not job_role: missing.append("Job Role")
            if not resume.strip(): missing.append("Resume")
            if not job_desc.strip(): missing.append("Job Description")

            if missing:
                st.warning(f"Please fill in: {', '.join(missing)}")
            else:
                with st.spinner("Running prediction through trained model..."):
                    result = predict_candidate(
                        name=name, age=age, gender=gender,
                        race=race, ethnicity=ethnicity,
                        job_role=job_role, resume=resume,
                        job_description=job_desc,
                    )

                if "error" in result:
                    st.error(result["error"])
                else:
                    st.subheader("Prediction Result")

                    if result["prediction"] == 1:
                        st.success(f"**{name}** is a **good match** for this position.")
                    else:
                        st.error(f"**{name}** is **not a good match** for this position.")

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

                    with st.expander("Candidate Info"):
                        st.json({
                            "Name": result["name"],
                            "Age": result["age"],
                            "Gender": result["gender"],
                            "Race": result["race"],
                            "Ethnicity": result["ethnicity"],
                            "Job Role": result["job_role"],
                        })

    with tab2:
        st.markdown("Rank all candidates in the dataset by fit for a job description.")

        job_desc2 = st.text_area(
            "Job Description",
            height=200,
            placeholder="Paste the job description here...",
            key="jd2",
        )

        if st.button("Find Best Candidates", type="primary", key="rank"):
            if not job_desc2.strip():
                st.warning("Please enter a job description.")
                return

            with st.spinner("Ranking all candidates..."):
                results = rank_candidates(job_desc2)

            st.success(f"Found {len(results)} candidates — showing top 10")

            top = results.head(10)
            st.dataframe(top, width="stretch")

            st.subheader("Best Match")
            best = results.iloc[0]
            st.info(
                f"**{best['Job Applicant Name']}** — "
                f"Role: {best['Job Roles']} — "
                f"Score: {best['Match Score']:.3f}"
            )


if __name__ == "__main__":
    main()

import streamlit as st
import json
st.set_page_config(page_title="Gensokyo", layout="wide")

st.title("Gensokyo")
st.markdown("""
Welcome to the triage system. This assistent usses Machine Learning to analyse candidates based on their merit, previweing the probability of an *Best Match*.
""")

try:
    with open('roles_mapping.json', 'r', encoding='utf-8') as f:
        mapping = json.load(f)
        
    roles_mapping = {numero: nome for nome, numero in mapping.items()}
    list_numbers = list(roles_mapping.keys())
    
except FileNotFoundError:
    st.error("Error:file not found!")
    roles_mapping = {0: "Error loading roles"}
    list_numbers = [0]
st.divider()

with st.sidebar:
    st.header("Insert new Candidate")
    st.markdown("Fill in the data extracted from the curriculum:")
    
    with st.form(key="form_candidato"):
        
        job_role = st.selectbox(
            "Role", 
            options=list_numbers,
            format_func=lambda x: roles_mapping[x]
        )
        
        nivel_edu = st.selectbox(
            "Maximum level of education", 
            options=[0, 1, 2, 3],
            format_func=lambda x: {0: "Other", 1: "Bachelor", 2: "Master", 3: "PHD"}[x]
        )
        
        nivel_exp = st.slider(
            "Level experience", 
            min_value=1, max_value=3, value=1,
            help="1: Júnior/Entry, 2: Mid, 3: Senior"
        )
        
        num_skills = st.number_input(
            "Number of technical skills", 
            min_value=0, max_value=20, value=5, step=1
        )
        
        has_cert = st.checkbox("Has relevant certifications?")

        submit_button = st.form_submit_button(label="Analyse candidate")


if submit_button:
    st.info("Inputs are working")
    st.write("Data collected:")
    st.write({
        "Role": job_role,
        "Educação": nivel_edu,
        "Experiência": nivel_exp,
        "Skills": num_skills,
        "Certificação": has_cert
    })


import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import json
df = pd.read_csv('../data/job_applicant_dataset.csv')
print(f"Dataset carregado: {df.shape[0]} linhas, {df.shape[1]} colunas")

names = df['Job Applicant Name'].reset_index(drop=True)

df_clean = df.drop(columns=['Race', 'Ethnicity', 'Job Applicant Name'])

df_clean['Gender_Encoded'] = LabelEncoder().fit_transform(df_clean['Gender'])
df_clean = df_clean.drop(columns=['Gender'])

def parse_resume(text):
    text = str(text).lower()
    if 'senior' in text:
        exp = 3
    elif 'mid' in text:
        exp = 2
    else:
        exp = 1
    if 'phd' in text or 'doctorate' in text:
        edu = 3
    elif 'master' in text:
        edu = 2
    elif 'bachelor' in text:
        edu = 1
    else:
        edu = 0
    match = re.search(r'proficient in (.+?)(?:,\s*with)', text)
    if match:
        num_skills = len(match.group(1).split(','))
    else:
        num_skills = 0
    has_cert = 1 if 'certif' in text else 0
    return pd.Series([exp, edu, num_skills, has_cert])

print("Extracting features from resume...")
df_clean[['level_Experience', 'level_Education', 'Num_Skills', 'has_Cert']] = \
    df_clean['Resume'].apply(parse_resume)

le_roles = LabelEncoder()
df_clean['Job_Role_Encoded'] = le_roles.fit_transform(df_clean['Job Roles'])

role_mapping = dict(zip(le_roles.classes_, le_roles.transform(le_roles.classes_)))
role_mapping_clean = {str(nome): int(numero) for nome, numero in role_mapping.items()}

with open('roles_mapping.json', 'w', encoding='utf-8') as f:
    json.dump(role_mapping_clean, f, ensure_ascii=False, indent=4)
print(f"\nRoles encodded: ({len(role_mapping)}):")
for role, code in sorted(role_mapping.items()):
    print(f"  {code:2d} → {role}")

df_clean = df_clean.drop(columns=['Resume', 'Job Roles', 'Job Description'])

train, temp = train_test_split(df_clean, test_size=0.30, random_state=42)
val, test   = train_test_split(temp,     test_size=0.50, random_state=42)

train_display = train.copy()
val_display   = val.copy()
test_display  = test.copy()

train_display.insert(0, 'Job Applicant Name', names[train.index])
val_display.insert(0,   'Job Applicant Name', names[val.index])
test_display.insert(0,  'Job Applicant Name', names[test.index])

train_display.to_csv('../data/train.csv', index=False)
val_display.to_csv(  '../data/val.csv',   index=False)
test_display.to_csv( '../data/test.csv',  index=False)


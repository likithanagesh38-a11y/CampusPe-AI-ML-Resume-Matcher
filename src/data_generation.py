
import pandas as pd
import random
import os

random.seed(42)

profiles = [
    {
        "role": "Data Analyst",
        "skills": ["Python", "SQL", "Excel", "Tableau", "Power BI"],
        "qualification": "Bachelors in Computer Science",
        "experience": 2
    },
    {
        "role": "Data Scientist",
        "skills": ["Python", "Machine Learning", "Pandas", "NumPy", "Statistics"],
        "qualification": "Masters in Data Science",
        "experience": 3
    },
    {
        "role": "Web Developer",
        "skills": ["HTML", "CSS", "JavaScript", "React", "Node.js"],
        "qualification": "Bachelors in Computer Science",
        "experience": 2
    },
    {
        "role": "AI Engineer",
        "skills": ["Python", "Deep Learning", "TensorFlow", "PyTorch", "NLP"],
        "qualification": "Masters in Computer Science",
        "experience": 3
    },
    {
        "role": "Business Analyst",
        "skills": ["Excel", "SQL", "Power BI", "Communication", "Statistics"],
        "qualification": "Bachelors in Business Administration",
        "experience": 1
    }
]

other_skills = ["Java", "C++", "AWS", "Git", "Docker"]

other_qualifications = [
    "Diploma",
    "Bachelors in Mechanical Engineering",
    "Bachelors in Electronics",
    "Bachelors in Business Administration",
    "Masters in Computer Science"
]

rows = []

for _ in range(1500):
    job = random.choice(profiles)

    # Generate candidates with varied skill coverage
    skill_count = random.randint(0, len(job["skills"]))

    resume_skills = random.sample(
        job["skills"], skill_count
    )

    if random.random() < 0.3:
        resume_skills += random.sample(
            other_skills, random.randint(1, 2)
        )

    experience = random.randint(0, 5)

    # Introduce qualification variations
    if random.random() < 0.7:
        qualification = job["qualification"]
    else:
        qualification = random.choice(other_qualifications)

    matched_skills = len(
        set(resume_skills) & set(job["skills"])
    )

    skill_ratio = matched_skills / len(job["skills"])

    experience_match = experience >= job["experience"]
    qualification_match = (
        qualification == job["qualification"]
    )

    # Synthetic ground-truth scoring rule
    score = (
        0.65 * skill_ratio
        + 0.20 * experience_match
        + 0.15 * qualification_match
    )

    if score >= 0.72:
        label = "Suitable"
    elif score >= 0.38:
        label = "Partially Suitable"
    else:
        label = "Unsuitable"

    resume = (
        f"Candidate has {experience} years of experience. "
        f"Skills: {', '.join(resume_skills)}. "
        f"Qualification: {qualification}."
    )

    job_description = (
        f"Looking for a {job['role']}. "
        f"Required skills: {', '.join(job['skills'])}. "
        f"Required qualification: {job['qualification']}. "
        f"Minimum experience: {job['experience']} years."
    )

    rows.append({
        "job_role": job["role"],
        "resume": resume,
        "job_description": job_description,
        "resume_skills": ", ".join(resume_skills),
        "required_skills": ", ".join(job["skills"]),
        "experience": experience,
        "required_experience": job["experience"],
        "qualification": qualification,
        "required_qualification": job["qualification"],
        "skill_coverage": round(skill_ratio, 3),
        "experience_match": int(experience_match),
        "qualification_match": int(qualification_match),
        "synthetic_score": round(score, 3),
        "label": label
    })

df = pd.DataFrame(rows)

os.makedirs("data/raw", exist_ok=True)

df.to_csv(
    "data/raw/resume_job_dataset.csv",
    index=False
)

print("Improved dataset generated successfully!")
print("Total records:", len(df))

print("\nSuitability distribution:")
print(df["label"].value_counts())

print("\nPercentage distribution:")
print(
    df["label"].value_counts(normalize=True).mul(100).round(2)
)

print("\nJob role distribution:")
print(df["job_role"].value_counts())

print("\nDataset shape:", df.shape)

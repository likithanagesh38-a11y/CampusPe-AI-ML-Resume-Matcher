
import re
import joblib
from pathlib import Path


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"

model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

def clean_text(text):
    """Clean resume and job-description text."""
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9+#.\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# --------------------------------------------------
# SKILL EXTRACTION
# --------------------------------------------------

def extract_required_skills(job_description):
    """
    Extract required skills from a job description.
    Supports skills listed on a separate line.
    """

    match = re.search(
        r"required skills\s*:\s*([^\n\r]*)",
        job_description,
        re.IGNORECASE
    )

    if not match:
        return []

    skills_text = match.group(1)

    skills = [
        skill.strip().strip(".;")
        for skill in skills_text.split(",")
        if skill.strip().strip(".;")
    ]

    return skills


def find_matched_skills(resume, required_skills):
    """Find required skills mentioned in the resume."""

    matched = []
    resume_lower = resume.lower()

    for skill in required_skills:

        pattern = (
            r"(?<![a-zA-Z0-9])"
            + re.escape(skill)
            + r"(?![a-zA-Z0-9])"
        )

        if re.search(pattern, resume_lower, re.IGNORECASE):
            matched.append(skill)

    return matched


# --------------------------------------------------
# EXPERIENCE EXTRACTION
# --------------------------------------------------

def extract_experience(text):
    """Extract years of experience."""

    match = re.search(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        text,
        re.IGNORECASE
    )

    if match:
        return float(match.group(1))

    if re.search(
        r"\bfresher\b|\bno experience\b",
        text,
        re.IGNORECASE
    ):
        return 0.0

    return None


# --------------------------------------------------
# QUALIFICATION EXTRACTION
# --------------------------------------------------

def extract_qualification(text):
    """Extract required qualification."""

    match = re.search(
        r"(?:required qualification|qualification)"
        r"\s*:\s*([^\n.]+)",
        text,
        re.IGNORECASE
    )

    if match:
        return match.group(1).strip()

    return None


def check_qualification(resume, required_qualification):
    """Check whether the candidate appears to meet the qualification."""

    if not required_qualification:
        return None

    resume_lower = resume.lower()
    required_lower = required_qualification.lower()

    # Direct match
    if required_lower in resume_lower:
        return True

    subject_aliases = {
        "computer science": [
            "computer science",
            "cse",
            "computer engineering"
        ],
        "business administration": [
            "business administration",
            "bba",
            "mba"
        ],
        "data science": [
            "data science"
        ],
    }

    level_aliases = {
        "bachelors": [
            "bachelor",
            "bachelors",
            "b.e",
            "be ",
            "b.tech",
            "btech",
            "undergraduate"
        ],
        "masters": [
            "master",
            "masters",
            "m.e",
            "m.tech",
            "mtech",
            "postgraduate",
            "m.s",
            "ms "
        ],
    }

    subject_found = True

    for subject, aliases in subject_aliases.items():
        if subject in required_lower:
            subject_found = any(
                alias in resume_lower for alias in aliases
            )
            break

    level_found = True

    for level, aliases in level_aliases.items():
        if level in required_lower:
            level_found = any(
                alias in resume_lower for alias in aliases
            )
            break

    return subject_found and level_found


# --------------------------------------------------
# MAIN PREDICTION FUNCTION
# --------------------------------------------------

def predict(resume, job_description):
    """
    Predict candidate-job suitability.

    Returns:
    - Matching score
    - ML prediction
    - Rule-based label
    - Matched skills
    - Missing skills
    - Missing mandatory requirements
    - Experience assessment
    - Qualification assessment
    - Prediction explanation
    """

    resume = str(resume)
    job_description = str(job_description)

    # 1. ML prediction

    combined_text = (
        clean_text(resume)
        + " "
        + clean_text(job_description)
    )

    ml_prediction = str(model.predict([combined_text])[0])

    # 2. Extract and match skills

    required_skills = extract_required_skills(job_description)

    matched_skills = find_matched_skills(
        resume,
        required_skills
    )

    missing_skills = [
        skill
        for skill in required_skills
        if skill not in matched_skills
    ]

    if required_skills:
        skill_coverage = (
            len(matched_skills) / len(required_skills)
        )
    else:
        skill_coverage = 0.0

    # 3. Experience assessment

    candidate_experience = extract_experience(resume)
    required_experience = extract_experience(job_description)

    if (
        candidate_experience is not None
        and required_experience is not None
    ):

        experience_match = (
            candidate_experience >= required_experience
        )

        experience_assessment = (
            f"{candidate_experience:g} years provided; "
            f"{required_experience:g} years required. "
            + (
                "Requirement met."
                if experience_match
                else "Requirement not met."
            )
        )

    else:
        experience_match = None
        experience_assessment = (
            "Experience information is incomplete."
        )

    # 4. Qualification assessment

    required_qualification = extract_qualification(
        job_description
    )

    qualification_match = check_qualification(
        resume,
        required_qualification
    )

    if qualification_match is True:
        qualification_assessment = (
            "Required qualification appears to be met."
        )

    elif qualification_match is False:
        qualification_assessment = (
            "Required qualification could not be verified."
        )

    else:
        qualification_assessment = (
            "Qualification information is incomplete."
        )

    # 5. Rule-based matching score

    experience_score = (
        1.0 if experience_match is True else 0.0
    )

    qualification_score = (
        1.0 if qualification_match is True else 0.0
    )

    score = (
        0.65 * skill_coverage
        + 0.20 * experience_score
        + 0.15 * qualification_score
    ) * 100

    score = round(score, 2)

    if score >= 72:
        rule_based_label = "Suitable"

    elif score >= 38:
        rule_based_label = "Partially Suitable"

    else:
        rule_based_label = "Unsuitable"

    # 6. Missing mandatory requirements

    missing_requirements = list(missing_skills)

    if experience_match is False:
        missing_requirements.append(
            f"Minimum experience: {required_experience:g} years"
        )

    elif experience_match is None:
        missing_requirements.append(
            "Experience could not be verified"
        )

    if qualification_match is False:
        missing_requirements.append(
            f"Required qualification: {required_qualification}"
        )

    elif qualification_match is None:
        missing_requirements.append(
            "Qualification could not be verified"
        )

    # 7. Explanation

    explanation = (
        f"The ML model predicted '{ml_prediction}'. "
        f"The candidate matched {len(matched_skills)} out of "
        f"{len(required_skills)} required skills. "
        f"Skill coverage is {skill_coverage * 100:.1f}%. "
        f"The rule-based matching score is {score}/100. "
        "This score follows the synthetic dataset's scoring rubric."
    )

    # 8. JSON-serializable output

    return {
        "matching_score": score,
        "suitability_label": ml_prediction,
        "rule_based_label": rule_based_label,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "missing_mandatory_requirements": missing_requirements,
        "experience_assessment": experience_assessment,
        "qualification_assessment": qualification_assessment,
        "prediction_explanation": explanation
    }


# --------------------------------------------------
# TESTING
# --------------------------------------------------

if __name__ == "__main__":

    test_cases = [
        {
            "name": "Suitable Candidate",
            "resume": """
            Name: Rahul Sharma
            Education: Bachelor's Degree in Computer Science
            Experience: 3 years as a Data Analyst
            Skills: Python, SQL, Excel, Tableau, Power BI,
            Statistics, Data Visualization
            """
        },
        {
            "name": "Partially Suitable Candidate",
            "resume": """
            Qualification: Bachelors in Computer Science.
            Experience: 1 year.
            Skills: Python, SQL.
            """
        },
        {
            "name": "Unsuitable Candidate",
            "resume": """
            Qualification: Bachelors in Arts.
            Experience: 0 years.
            Skills: HTML, CSS, JavaScript.
            """
        }
    ]

    sample_job = """
    Job Role: Data Analyst

    Required Skills: Python, SQL, Excel, Tableau, Power BI

    Required Qualification: Bachelors in Computer Science

    Minimum Experience: 2 years.
    """

    for case in test_cases:

        print("\n" + "=" * 50)
        print("TEST:", case["name"])
        print("=" * 50)

        result = predict(
            case["resume"],
            sample_job
        )

        for key, value in result.items():
            print(f"{key}: {value}")

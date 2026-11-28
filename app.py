
import streamlit as st
import sys
import html
from pathlib import Path
from PyPDF2 import PdfReader

# Import prediction module
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from predict import predict


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="TalentMatch AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #f4f7fc;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #102b50, #173e70);
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    .brand {
        font-size: 27px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 3px;
    }

    .sidebar-subtitle {
        font-size: 11px;
        letter-spacing: 2px;
        color: #c7d9f5;
        margin-bottom: 28px;
    }

    .main-title {
        font-size: 34px;
        font-weight: 800;
        color: #173e70;
        margin-bottom: 5px;
    }

    .main-subtitle {
        color: #64748b;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .section-card {
        background: white;
        padding: 23px;
        border-radius: 14px;
        border: 1px solid #e4eaf3;
        margin-bottom: 18px;
    }

    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 13px;
        border: 1px solid #e4eaf3;
        text-align: center;
    }

    .metric-value {
        font-size: 29px;
        font-weight: 800;
        color: #173e70;
    }

    .metric-label {
        color: #64748b;
        font-size: 13px;
    }

    .info-text {
        color: #64748b;
        font-size: 13px;
    }

    .skill-chip {
        display: inline-block;
        background: #e8f1ff;
        color: #174a86;
        padding: 7px 12px;
        border-radius: 20px;
        margin: 4px;
        font-size: 13px;
    }

    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 12px;
        padding: 25px;
    }

    div.stButton > button {
        background-color: #1d5da8;
        color: white;
        border-radius: 9px;
        border: none;
        padding: 10px 22px;
        font-weight: 600;
    }

    div.stButton > button:hover {
        background-color: #123f75;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""

if "job_description" not in st.session_state:
    st.session_state.job_description = ""


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown('<div class="brand">📄 TalentMatch AI</div>',
                unsafe_allow_html=True)

    st.markdown(
        '<div class="sidebar-subtitle">INTELLIGENT RESUME ANALYSIS</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Resume Analyzer",
            "📊 Matching Results",
            "🧠 Model Insights"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown("### How it works")

    st.markdown("""
    1. Upload or enter a resume.
    2. Paste a job description.
    3. Analyze the candidate.
    4. Review matching results.
    """)

    st.markdown("---")

    st.caption("Developed as an AI/ML internship project.")


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def display_skills(skills, empty_message):
    if skills:
        for skill in skills:
            safe_skill = html.escape(str(skill))
            st.markdown(
                f'<span class="skill-chip">{safe_skill}</span>',
                unsafe_allow_html=True
            )
    else:
        st.info(empty_message)


def show_analysis_results(result):

    score = result.get("matching_score", 0)
    ml_label = result.get("suitability_label", "Not available")
    rule_label = result.get("rule_based_label", "Not available")

    try:
        score = float(score)
    except (TypeError, ValueError):
        score = 0

    score = max(0, min(100, score))

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{score:.1f}%</div>
            <div class="metric-label">Matching Score</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="font-size:21px">
                {html.escape(str(ml_label))}
            </div>
            <div class="metric-label">ML Prediction</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="font-size:21px">
                {html.escape(str(rule_label))}
            </div>
            <div class="metric-label">Rule-Based Result</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.progress(score / 100)

    tab1, tab2, tab3 = st.tabs([
        "🛠 Skills Analysis",
        "📋 Requirements",
        "🔍 Detailed Assessment"
    ])

    with tab1:
        st.subheader("Matched Skills")
        display_skills(
            result.get("matched_skills", []),
            "No matched skills identified."
        )

        st.subheader("Missing Skills")
        display_skills(
            result.get("missing_skills", []),
            "No missing skills identified."
        )

    with tab2:
        st.subheader("Missing Mandatory Requirements")
        missing = result.get("missing_mandatory_requirements", [])

        if missing:
            for item in missing:
                st.warning(str(item))
        else:
            st.success("No missing mandatory requirements identified.")

    with tab3:
        st.subheader("Experience Assessment")
        st.write(
            result.get("experience_assessment", "Not available")
        )

        st.subheader("Qualification Assessment")
        st.write(
            result.get("qualification_assessment", "Not available")
        )

        st.subheader("Prediction Explanation")
        st.write(
            result.get("prediction_explanation", "Not available")
        )

    st.warning(
        "This is an experimental resume-matching prototype. "
        "The score is based on a synthetic dataset and should not "
        "be interpreted as a real hiring probability."
    )


# --------------------------------------------------
# PAGE 1: RESUME ANALYZER
# --------------------------------------------------

if page == "🏠 Resume Analyzer":

    st.markdown(
        '<div class="main-title">AI Resume Matcher</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-subtitle">'
        'Analyze candidate profiles and identify how well they match '
        'job requirements.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("### 👤 Candidate Information")

    left, right = st.columns(2)

    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)

        st.subheader("📄 Candidate Resume")

        input_method = st.radio(
            "Choose resume input method",
            ["Enter resume text", "Upload PDF"],
            horizontal=True
        )

        resume_text = ""

        if input_method == "Enter resume text":
            resume_text = st.text_area(
                "Paste candidate resume",
                value=st.session_state.resume_text,
                height=300,
                placeholder="Enter the candidate's resume here..."
            )

        else:
            uploaded_file = st.file_uploader(
                "Upload resume PDF",
                type=["pdf"]
            )

            if uploaded_file is not None:
                try:
                    reader = PdfReader(uploaded_file)
                    resume_text = "\n".join(
                        page.extract_text() or ""
                        for page in reader.pages
                    )
                    st.success("PDF uploaded successfully.")

                    if not resume_text.strip():
                        st.warning(
                            "No selectable text found. "
                            "This PDF may be scanned."
                        )
                except Exception as error:
                    st.error(f"Could not read PDF: {error}")

        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)

        st.subheader("💼 Job Description")

        job_description = st.text_area(
            "Paste the complete job description for better analysis",
            value=st.session_state.job_description,
            height=300,
            placeholder=(
                "Enter job title, required skills, "
                "qualifications and experience..."
            )
        )

        st.markdown('</div>', unsafe_allow_html=True)

    if st.button("🔍 Analyze Resume", use_container_width=True):

        if not resume_text.strip():
            st.error("Please enter resume text or upload a readable PDF.")

        elif not job_description.strip():
            st.error("Please enter a job description.")

        else:
            with st.spinner("Analyzing candidate profile..."):
                try:
                    result = predict(resume_text, job_description)

                    st.session_state.analysis_result = result
                    st.session_state.resume_text = resume_text
                    st.session_state.job_description = job_description

                    st.success("Resume analysis completed successfully!")

                except Exception as error:
                    st.error(f"Analysis failed: {error}")

    if st.session_state.analysis_result is not None:
        st.markdown("---")
        st.subheader("📊 Latest Analysis")
        show_analysis_results(st.session_state.analysis_result)

        st.info(
            "You can open the Matching Results page from the sidebar "
            "to view your analysis separately."
        )


# --------------------------------------------------
# PAGE 2: MATCHING RESULTS
# --------------------------------------------------

elif page == "📊 Matching Results":

    st.markdown(
        '<div class="main-title">Matching Results</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-subtitle">'
        'Review the candidate matching score and suitability analysis.'
        '</div>',
        unsafe_allow_html=True
    )

    if st.session_state.analysis_result is None:
        st.info(
            "No analysis is available yet. Go to Resume Analyzer, "
            "enter a resume and job description, and click Analyze Resume."
        )

    else:
        show_analysis_results(st.session_state.analysis_result)


# --------------------------------------------------
# PAGE 3: MODEL INSIGHTS
# --------------------------------------------------

elif page == "🧠 Model Insights":

    st.markdown(
        '<div class="main-title">Model Insights</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-subtitle">'
        'Understand the machine learning approach used in TalentMatch AI.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("### 🤖 Machine Learning Models")

    model_data = {
        "Logistic Regression": {
            "Accuracy": "70.00%",
            "Macro F1": "0.7082"
        },
        "Linear SVM": {
            "Accuracy": "72.59%",
            "Macro F1": "0.7281"
        },
        "Random Forest": {
            "Accuracy": "74.44%",
            "Macro F1": "0.7482"
        }
    }

    for model_name, metrics in model_data.items():
        with st.expander(model_name):
            st.write(f"**Test Accuracy:** {metrics['Accuracy']}")
            st.write(f"**Test Macro F1:** {metrics['Macro F1']}")

    st.markdown("---")

    st.markdown("### 🏆 Selected Model")

    st.success("Random Forest Classifier")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Test Accuracy", "74.44%")

    with col2:
        st.metric("Test Macro F1", "0.7482")

    st.markdown("---")

    st.markdown("### ⚙️ Technologies Used")

    st.write("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - TF-IDF text vectorization
    - Random Forest Classifier
    - Streamlit
    - PyPDF2
    """)

    st.markdown("### 📚 Dataset Information")

    st.write("""
    - Dataset type: Synthetic resume-job matching dataset
    - Original records: 1,500
    - Cleaned records: 1,348
    - Job roles: 5
    - Target classes: Suitable, Partially Suitable, Unsuitable
    """)

    st.markdown("### ⚠️ Model Limitations")

    st.write("""
    - Training labels were generated using predefined rules.
    - The dataset does not represent verified real-world hiring decisions.
    - Performance on unseen job roles has not been established.
    - Text-based matching may miss context and equivalent skills.
    - Human review is necessary before making recruitment decisions.
    """)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    TalentMatch AI | AI/ML Internship Project
</div>
""", unsafe_allow_html=True)

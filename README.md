# 📄 AI-Powered Resume Matcher

An AI-powered resume matching application that evaluates how well a candidate's resume matches a job description using Natural Language Processing (NLP) and Machine Learning.

## 1. Project Overview

The system analyzes candidate resumes and job descriptions to assess suitability for a particular job role.

### Key Features

- Resume input through text or PDF upload.
- Job description text input.
- Resume-job matching score (0–100).
- ML-based suitability prediction.
- Rule-based suitability assessment.
- Matched and missing skills identification.
- Missing mandatory requirements.
- Experience and qualification assessment.
- Prediction explanation.
- Interactive Streamlit interface.

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas, NumPy | Data processing |
| Scikit-learn | Machine learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Classification model |
| Linear SVM | Classification model |
| Random Forest | Classification model |
| Matplotlib, Seaborn | Data visualization |
| Streamlit | Web application |
| PyPDF2 | PDF text extraction |
| Joblib | Model serialization |

## 3. Dataset Description

A synthetic dataset was generated specifically for this project.

- Original records: 1,500
- Records after duplicate removal: 1,348
- Job roles: 5
- Suitability categories:
  - Suitable
  - Partially Suitable
  - Unsuitable

The dataset contains resume text, job descriptions, required skills, candidate experience, qualifications and suitability labels.

**Dataset limitation:** The labels were generated using a predefined scoring formula. They are synthetic and do not represent independently verified recruitment decisions.

## 4. Project Structure

```text
CampusPe_AI_ML_Resume_Matcher/
│
├── app.py
├── README.md
├── REPORT.md
├── AI_DISCLOSURE.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── best_model.pkl
│
├── src/
│   ├── data_generation.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── role_analysis.py
│   ├── label_audit.py
│   ├── verify_ground_truth.py
│   ├── train.py
│   └── predict.py
│
└── results/
    ├── eda/
    └── evaluation/
```

## 5. Data Processing and Exploratory Data Analysis

The project includes:
- Duplicate record removal.
- Missing-value handling.
- Text cleaning and normalization.
- Resume and job-description preprocessing.
- Suitability label distribution analysis.
- Candidate experience analysis.
- Qualification matching analysis.
- Skill coverage analysis.
- Job-role suitability analysis.

Five exploratory visualizations and an additional job-role analysis visualization were generated.

## 6. Machine Learning Models

Three classification algorithms were compared:

1. Logistic Regression
2. Linear Support Vector Machine
3. Random Forest Classifier

TF-IDF vectorization was used to convert resume and job-description text into numerical features.

The dataset was split using stratified sampling:
- Training data: 80%
- Testing data: 20%

Five-fold stratified cross-validation on the training data was used for model selection.

### Model Evaluation Results

| Model | Test Accuracy | Macro Precision | Macro Recall | Test Macro F1 |
|---|---:|---:|---:|---:|
| Random Forest | 74.44% | 0.7489 | 0.7542 | 0.7482 |
| Logistic Regression | 70.00% | 0.7043 | 0.7127 | 0.7082 |
| Linear SVM | 72.59% | 0.7326 | 0.7242 | 0.7281 |

Random Forest was selected based on its slightly higher mean cross-validation Macro F1-score.

The cross-validation scores of Random Forest and Logistic Regression were nearly identical. Therefore, the selection does not demonstrate a decisive performance advantage.

## 7. Resume Prediction System

The prediction function is implemented in:

`src/predict.py`

The function:

```python
predict(resume, job_description)
```

Returns a JSON-serializable dictionary containing:

- Matching score.
- ML suitability prediction.
- Rule-based suitability label.
- Matched skills.
- Missing skills.
- Missing mandatory requirements.
- Experience assessment.
- Qualification assessment.
- Prediction explanation.

The ML prediction and rule-based assessment are displayed separately because their results may differ.

The matching score follows the synthetic dataset's scoring formula. It is not a probability of getting hired.

## 8. How to Run the Project

### Step 1: Install dependencies

Open the terminal in the project directory and execute:

```bash
pip install -r requirements.txt
```

### Step 2: Generate the dataset

```bash
python src/data_generation.py
```

### Step 3: Preprocess the dataset

```bash
python src/preprocessing.py
```

### Step 4: Perform exploratory data analysis

```bash
python src/eda.py
```

### Step 5: Perform job-role analysis

```bash
python src/role_analysis.py
```

### Step 6: Train and evaluate models

```bash
python src/train.py
```

This generates the trained model and evaluation results.

### Step 7: Launch the application

```bash
streamlit run app.py
```

The application opens in your web browser.

## 9. Application Testing

The application was tested using:

**Test 1: Manual resume text input**
- Entered resume details.
- Entered a job description.
- Verified matching skills and suitability results.

**Test 2: PDF resume upload**
- Uploaded a PDF resume.
- Successfully extracted readable resume text.
- Generated matching and suitability results.

Both input methods were successfully tested.

## 10. Limitations

- The dataset is synthetically generated.
- Only five job roles are represented.
- The model has limited contextual understanding.
- Different resume formats may affect information extraction.
- Experience extraction may fail when experience is expressed in unusual formats.
- The system has not been validated on a large, independently verified real-world recruitment dataset.

## 11. Future Enhancements

- Include additional job roles and candidate profiles.
- Improve skill extraction and synonym recognition.
- Improve experience and qualification extraction.
- Combine structured features with NLP-based representations.
- Test generalization on unseen job roles.
- Validate performance using independently verified real-world data.

## 12. Responsible Use

This project is an experimental resume-matching system. Its predictions should support human review and should not be used as the sole basis for hiring or rejection decisions.

## 13. Author

Developed as part of an AI/ML internship technical assignment.
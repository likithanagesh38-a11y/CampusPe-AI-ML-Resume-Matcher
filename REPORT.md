### Error Analysis

Five incorrect predictions were examined using the original synthetic scoring formula. The analysis revealed that the TF-IDF-based models sometimes overestimated or underestimated candidate suitability.

The model occasionally assigned higher suitability to candidates with relevant technical keywords despite insufficient experience or low skill coverage. It also underestimated some suitable candidates whose overall skill coverage, experience and qualification produced a high synthetic score.

These errors indicate that text similarity alone does not adequately capture numerical experience requirements and the combined contribution of skills and qualifications.

**Proposed improvements:**
1. Extract skills explicitly from resumes and job descriptions.
2. Compare experience against the stated minimum requirement.
3. Compare qualifications using structured matching rules.
4. Combine structured features with text-based model predictions.
5. Test the improved approach on an independent evaluation set.

The analysis is limited by the synthetic nature of the dataset and its automatically generated labels.
### Application Testing

The Streamlit application was tested using both manually entered resume text and an uploaded PDF resume.

**Test 1: Resume text input**
- Entered a sample Data Analyst resume and job description.
- The application successfully identified all five required skills.
- The rule-based matching score was 100/100.
- The ML model and rule-based assessment produced different predictions, demonstrating that the two approaches can disagree.

**Test 2: PDF resume upload**
- Uploaded a PDF resume.
- The application successfully extracted readable text from the PDF.
- It identified five matching skills and verified the qualification.
- The matching score was 80/100 because experience information could not be verified.
- The application displayed the missing experience information rather than claiming that the requirement was met.

**Testing conclusion**

Both resume input methods worked successfully. The application displayed the matching score, ML prediction, rule-based assessment, matched skills, missing requirements, experience assessment, qualification assessment and prediction explanation.

A limitation observed during testing was that experience information could not always be extracted from PDF resumes. Further improvements to experience extraction are needed.
## Critical Thinking and Problem-Solving

### 1. How would you verify a model claiming 98% accuracy?

I would not accept 98% accuracy without independent verification. I would check the dataset quality, label generation process, class distribution and possibility of data leakage. I would evaluate the model on an independent test dataset and use metrics such as Macro F1-score, precision, recall and confusion matrix. In this project, the Random Forest achieved 74.44% test accuracy and 0.7482 Macro F1-score. Therefore, a 98% accuracy claim is not supported by my current experiments.

### 2. What could be the root causes of incorrect predictions?

Possible causes include:
- TF-IDF focuses on word frequency rather than fully understanding context.
- Relevant skills may be expressed using different names or abbreviations.
- Numerical experience requirements may not be adequately represented.
- The dataset uses automatically generated labels and simplified scoring rules.
- Similar job descriptions may contain overlapping keywords.

### 3. How would you improve the model without collecting more data?

I would improve preprocessing, normalize skill names, extract experience and qualifications as structured features, and combine these features with TF-IDF text representations. I would also tune model hyperparameters, compare alternative feature representations and perform more detailed error analysis.

### 4. How would you handle unseen skills, job roles and candidate profiles?

I would use a flexible skill extraction system rather than relying only on a fixed skill list. I would normalize abbreviations and synonyms, identify unknown terms and flag uncertain matches for review. For completely new job roles, I would avoid making confident predictions until the system has been evaluated on suitable examples from those roles.

### 5. How would you monitor model performance after deployment?

I would monitor prediction distributions, missing information, user feedback and performance on reviewed examples. I would periodically evaluate the model using newly verified data, track changes in input patterns and retrain or update the system when performance decreases.

### 6. What are three limitations and how would you address them?

**Limitation 1: Synthetic dataset**

The dataset is synthetically generated, and its labels follow a predefined scoring formula. It may not represent real hiring decisions.

Mitigation: Evaluate the system using independently reviewed, appropriately licensed real-world examples.

**Limitation 2: Limited job-role coverage**

The dataset contains only five predefined job roles.

Mitigation: Expand role coverage and test the system on job descriptions and profiles from previously unseen roles.

**Limitation 3: Limited contextual understanding**

TF-IDF may fail to understand synonyms, transferable skills and the context in which experience is described.

Mitigation: Introduce structured skill and experience extraction and evaluate contextual language representations.

### Overall Conclusion

This project demonstrates an AI-based resume and job-description matching system using text preprocessing, TF-IDF and machine-learning classification. The application also provides a rule-based matching score and interpretable requirement checks. The experiments show that the system can identify relevant skills and assess candidate profiles, but further validation on real-world data is necessary before using it for actual recruitment decisions.
# AI-Powered Resume Matcher

An AI-based application that analyzes how well a candidate's resume matches a given job description using Natural Language Processing (NLP) and Machine Learning.

## 1. Project Overview

The system evaluates candidate-job suitability by analyzing resume content and job requirements.

It provides:
- Resume and job-description matching score (0–100).
- ML-based suitability prediction.
- Rule-based suitability assessment.
- Matched and missing skills.
- Missing mandatory requirements.
- Experience and qualification assessment.
- Explanation of the prediction.

Users can enter resume text or upload a PDF through a Streamlit interface.

## 2. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Linear Support Vector Machine
- Random Forest
- Matplotlib and Seaborn
- Streamlit
- PyPDF2
- Joblib

## 3. Dataset

A synthetic dataset was generated specifically for this project.

- Original records: 1,500
- Records after duplicate removal: 1,348
- Job roles: 5
- Suitability categories:
  - Suitable
  - Partially Suitable
  - Unsuitable

The dataset includes resume text, job descriptions, skills, experience, qualifications and suitability labels.

**Important:** Labels were generated using a predefined scoring formula. They are synthetic labels and do not represent verified real-world recruitment decisions.

## 4. Project Structure

```text
CampusPe_AI_ML_Resume_Matcher/
│
├── app.py
├── README.md
├── REPORT.md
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
│   ├── train.py
│   └── predict.py
│
└── results/
    ├── eda/
    └── evaluation/
```

## 5. Model Development

Three machine-learning models were compared:

1. Logistic Regression
2. Linear Support Vector Machine
3. Random Forest Classifier

TF-IDF vectorization with unigram and bigram features was used to convert text into numerical features.

A stratified 80:20 train-test split was used. Five-fold stratified cross-validation on the training data was used for model selection.

### Model Comparison

| Model | Test Accuracy | Test Macro F1 |
|---|---:|---:|
| Random Forest | 74.44% | 0.7482 |
| Logistic Regression | 70.00% | 0.7082 |
| Linear SVM | 72.59% | 0.7281 |

Random Forest was selected based on its slightly higher mean cross-validation Macro F1-score.

The cross-validation scores of Random Forest and Logistic Regression were almost identical, so the difference should not be interpreted as a decisive advantage.

## 6. How to Run the Project

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd CampusPe_AI_ML_Resume_Matcher
```

Replace the placeholder with your actual GitHub repository URL.

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Generate the dataset

```bash
python src/data_generation.py
```

### Step 4: Preprocess the data

```bash
python src/preprocessing.py
```

### Step 5: Perform exploratory data analysis

```bash
python src/eda.py
python src/role_analysis.py
```

### Step 6: Train and evaluate the models

```bash
python src/train.py
```

### Step 7: Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## 7. Prediction Output

The prediction function returns:
- Matching score
- ML suitability prediction
- Rule-based suitability label
- Matched skills
- Missing skills
- Missing mandatory requirements
- Experience assessment
- Qualification assessment
- Prediction explanation

The ML prediction and rule-based assessment are displayed separately because they may disagree.

The matching score follows the synthetic dataset's scoring formula. It is not a probability of getting hired.

## 8. Limitations

- The dataset is synthetic and relatively small.
- Only five job roles are represented.
- TF-IDF has limited contextual understanding.
- Resume formats and experience descriptions can vary.
- The model has not been validated on a large, independently verified real-world hiring dataset.

## 9. Future Improvements

- Add more job roles and independently verified data.
- Improve skill extraction and synonym recognition.
- Extract experience and qualifications more reliably.
- Combine structured features with NLP representations.
- Evaluate performance on unseen job roles and real-world profiles.

## 10. Responsible Use

This application is an experimental resume-matching tool. Its output should support human review and should not be used as the sole basis for hiring or rejection decisions.

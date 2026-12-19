import os
os.environ.pop("SPARK_HOME", None)   # ignore any older Spark installed on this Mac

import streamlit as st
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

# Page configuration
st.set_page_config(page_title="Alzheimer's Disease Prediction", page_icon="🧠", layout="wide")

# The saved Spark ML pipeline folder sits next to this file
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "neuro_rf_pipeline")

# Exact column order expected by the trained VectorAssembler (32 features)
FEATURE_COLS = [
    "Age", "Gender", "Ethnicity", "EducationLevel", "BMI",
    "Smoking", "AlcoholConsumption", "PhysicalActivity", "DietQuality", "SleepQuality",
    "FamilyHistoryAlzheimers", "CardiovascularDisease", "Diabetes", "Depression",
    "HeadInjury", "Hypertension", "SystolicBP", "DiastolicBP",
    "CholesterolTotal", "CholesterolLDL", "CholesterolHDL", "CholesterolTriglycerides",
    "MMSE", "FunctionalAssessment", "MemoryComplaints", "BehavioralProblems", "ADL",
    "Confusion", "Disorientation", "PersonalityChanges", "DifficultyCompletingTasks",
    "Forgetfulness",
]

# Start Spark once and load the saved Spark ML pipeline
@st.cache_resource
def load_pipeline():
    spark = (SparkSession.builder.master("local[*]")
             .appName("Alzheimers_App")
             .config("spark.hadoop.fs.defaultFS", "file:///")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    return spark, PipelineModel.load(MODEL_PATH)

if not os.path.isdir(MODEL_PATH):
    st.error("Model folder 'neuro_rf_pipeline' not found. "
             "Run Spark.ipynb (through Step 12) first to create it.")
    st.stop()

spark, model = load_pipeline()

st.title("🧠 Alzheimer's Disease Prediction System")
st.write("Enter the patient's details below to predict the likelihood of Alzheimer's Disease.")

# Helper function for Yes/No conversion
def yes_no_to_int(val):
    return 1 if val == 'Yes' else 0

# Organize inputs into clean sections
st.header("1. Demographic Details")
col1, col2, col3, col4 = st.columns(4)
with col1:
    age = st.slider("Age (years)", min_value=60, max_value=90, value=75)
with col2:
    gender = st.selectbox("Gender", ['Male', 'Female'])
with col3:
    ethnicity = st.selectbox("Ethnicity", ['African American', 'Asian', 'Caucasian', 'Other'])
with col4:
    education = st.selectbox("Education Level", ["Bachelor's", 'High School', 'Higher', 'None'])

st.header("2. Lifestyle Factors")
col1, col2, col3 = st.columns(3)
with col1:
    bmi = st.slider("BMI", min_value=15.0, max_value=40.0, value=25.0, step=0.1)
    smoking = st.selectbox("Smoking", ['No', 'Yes'])
with col2:
    alcohol = st.slider("Alcohol Consumption (units/week)", min_value=0.0, max_value=20.0, value=5.0, step=0.5)
    physical_activity = st.slider("Physical Activity (hours/week)", min_value=0.0, max_value=10.0, value=5.0, step=0.5)
with col3:
    diet_quality = st.slider("Diet Quality Score (0-10)", min_value=0.0, max_value=10.0, value=5.0, step=0.1)
    sleep_quality = st.slider("Sleep Quality Score (4-10)", min_value=4.0, max_value=10.0, value=7.0, step=0.1)

st.header("3. Medical History")
col1, col2, col3 = st.columns(3)
with col1:
    family_history = st.selectbox("Family History of Alzheimer's", ['No', 'Yes'])
    cardiovascular = st.selectbox("Cardiovascular Disease", ['No', 'Yes'])
with col2:
    diabetes = st.selectbox("Diabetes", ['No', 'Yes'])
    depression = st.selectbox("Depression", ['No', 'Yes'])
with col3:
    head_injury = st.selectbox("Head Injury", ['No', 'Yes'])
    hypertension = st.selectbox("Hypertension", ['No', 'Yes'])

st.header("4. Clinical Measurements")
col1, col2, col3 = st.columns(3)
with col1:
    systolic_bp = st.slider("Systolic BP (mmHg)", min_value=90, max_value=180, value=120)
    diastolic_bp = st.slider("Diastolic BP (mmHg)", min_value=60, max_value=120, value=80)
with col2:
    chol_total = st.slider("Total Cholesterol (mg/dL)", min_value=150.0, max_value=300.0, value=200.0, step=1.0)
    chol_ldl = st.slider("LDL Cholesterol (mg/dL)", min_value=50.0, max_value=200.0, value=100.0, step=1.0)
with col3:
    chol_hdl = st.slider("HDL Cholesterol (mg/dL)", min_value=20.0, max_value=100.0, value=50.0, step=1.0)
    chol_triglycerides = st.slider("Triglycerides (mg/dL)", min_value=50.0, max_value=400.0, value=150.0, step=1.0)

st.header("5. Cognitive & Functional Assessments")
col1, col2, col3 = st.columns(3)
with col1:
    mmse = st.slider("MMSE Score (0-30)", min_value=0.0, max_value=30.0, value=20.0, step=0.5)
    functional_assessment = st.slider("Functional Assessment (0-10)", min_value=0.0, max_value=10.0, value=5.0, step=0.5)
with col2:
    adl = st.slider("Activities of Daily Living (ADL) (0-10)", min_value=0.0, max_value=10.0, value=5.0, step=0.5)
with col3:
    memory_complaints = st.selectbox("Memory Complaints", ['No', 'Yes'])
    behavioral_problems = st.selectbox("Behavioral Problems", ['No', 'Yes'])

st.header("6. Symptoms")
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    confusion = st.selectbox("Confusion", ['No', 'Yes'])
with col2:
    disorientation = st.selectbox("Disorientation", ['No', 'Yes'])
with col3:
    personality_changes = st.selectbox("Personality Changes", ['No', 'Yes'])
with col4:
    difficulty_tasks = st.selectbox("Difficulty Completing Tasks", ['No', 'Yes'])
with col5:
    forgetfulness = st.selectbox("Forgetfulness", ['No', 'Yes'])

# Convert categorical text inputs to numeric codes matching StringIndexer (alphabetAsc)
gender_val = 0 if gender == 'Male' else 1

ethnicity_map = {
    'African American': 0,
    'Asian': 1,
    'Caucasian': 2,
    'Other': 3
}
ethnicity_val = ethnicity_map[ethnicity]

education_map = {
    "Bachelor's": 0,
    'High School': 1,
    'Higher': 2,
    'None': 3
}
education_val = education_map[education]

# Arrange all 32 features in exact dataset column order
row = [(
    int(age),
    gender_val,
    ethnicity_val,
    education_val,
    float(bmi),
    yes_no_to_int(smoking),
    float(alcohol),
    float(physical_activity),
    float(diet_quality),
    float(sleep_quality),
    yes_no_to_int(family_history),
    yes_no_to_int(cardiovascular),
    yes_no_to_int(diabetes),
    yes_no_to_int(depression),
    yes_no_to_int(head_injury),
    yes_no_to_int(hypertension),
    int(systolic_bp),
    int(diastolic_bp),
    float(chol_total),
    float(chol_ldl),
    float(chol_hdl),
    float(chol_triglycerides),
    float(mmse),
    float(functional_assessment),
    yes_no_to_int(memory_complaints),
    yes_no_to_int(behavioral_problems),
    float(adl),
    yes_no_to_int(confusion),
    yes_no_to_int(disorientation),
    yes_no_to_int(personality_changes),
    yes_no_to_int(difficulty_tasks),
    yes_no_to_int(forgetfulness),
)]

st.markdown("---")

# Prediction Button
if st.button("Predict Alzheimer's Diagnosis", type="primary"):
    sdf = spark.createDataFrame(row, FEATURE_COLS)
    result = model.transform(sdf).select("prediction", "probability").first()
    prediction = int(result["prediction"])
    probability = result["probability"]

    if prediction == 1:
        st.error(f"⚠️ **High Risk: Positive for Alzheimer's Disease** (Confidence: {probability[1]*100:.2f}%)")
    else:
        st.success(f"✅ **Low Risk: Negative for Alzheimer's Disease** (Confidence: {probability[0]*100:.2f}%)")

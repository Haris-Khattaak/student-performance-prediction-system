
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Student Performance Analysis System",
    page_icon="🎓",
    layout="wide"
)

# Application title
st.title("🎓 Student Performance Prediction and Analysis System")

st.write(
    "An intelligent system for predicting academic performance, "
    "identifying dropout risk, and analyzing student learning behaviour."
)

# Model folder
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

# Load trained models
@st.cache_resource
def load_models():

    models = {
        "performance": joblib.load(os.path.join(MODEL_DIR, "performance_model.pkl")),
        "dropout_status": joblib.load(os.path.join(MODEL_DIR, "dropout_status_model.pkl")),
        "dropout_risk": joblib.load(os.path.join(MODEL_DIR, "dropout_risk_model.pkl")),
        "cluster_preprocessor": joblib.load(os.path.join(MODEL_DIR, "cluster_preprocessor.pkl")),
        "clustering": joblib.load(os.path.join(MODEL_DIR, "clustering_model.pkl")),
        "stage1": joblib.load(os.path.join(MODEL_DIR, "stage1_model.pkl")),
        "stage2": joblib.load(os.path.join(MODEL_DIR, "stage2_model.pkl")),
        "stage3": joblib.load(os.path.join(MODEL_DIR, "stage3_model.pkl")),
        "support_plans": joblib.load(os.path.join(MODEL_DIR, "support_plans.pkl"))
    }

    return models

models = load_models()

st.success("All trained models loaded successfully!")

st.info(
    "Note: This project uses a synthetic dataset for academic demonstration. "
    "Predictions are experimental and should not be treated as real student decisions."
)

# Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Section",
    [
        "Dashboard",
        "Academic Performance Prediction",
        "Dropout Prediction",
        "Student Learning Groups",
        "Early Warning System",
        "Feature Importance"
    ]
)

st.sidebar.markdown("---")
st.sidebar.write("Student Performance Analysis System")
st.sidebar.caption("Academic Project | BS Software Engineering")

# Dashboard Section
if page == "Dashboard":

    st.header("System Dashboard")

    st.write(
        "Welcome to the Student Performance Prediction and Analysis System."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset Records", "1,500")

    with col2:
        st.metric("Input Features", "12")

    with col3:
        st.metric("Learning Groups", "4")

    st.markdown("---")

    st.subheader("System Capabilities")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Academic Performance Prediction**
        - Predict student final grades.
        - Analyze academic performance.

        **Dropout Prediction**
        - Predict student enrollment status.
        - Identify dropout risk levels.

        **Feature Importance**
        - Identify features most useful for prediction.
        """)

    with col2:
        st.markdown("""
        **Student Learning Groups**
        - Group students by learning behaviour.
        - Provide group-based support plans.

        **Early Warning System**
        - Update risk after Assessment 1.
        - Update risk after Assessment 2.
        - Update risk after Assessment 3.
        """)

    st.markdown("---")

    st.caption(
        "This system uses synthetic student data for academic demonstration."
    )

# Academic Performance Prediction Section
elif page == "Academic Performance Prediction":

    st.header("Academic Performance Prediction")
    st.write("Enter student information to predict the final academic grade.")

    with st.form("performance_form"):

        col1, col2 = st.columns(2)

        with col1:
            attendance = st.number_input("Attendance Percentage", 0.0, 100.0, 85.0)
            study_hours = st.number_input("Study Hours Per Day", 0.0, 24.0, 3.0)
            previous_grade = st.number_input("Previous Grade", 0.0, 100.0, 60.0)
            assessment_1 = st.number_input("Assessment 1 Score", 0.0, 100.0, 30.0)
            assessment_2 = st.number_input("Assessment 2 Score", 0.0, 100.0, 40.0)
            assessment_3 = st.number_input("Assessment 3 Score", 0.0, 100.0, 40.0)

        with col2:
            sleep_hours = st.number_input("Sleep Hours Per Day", 0.0, 24.0, 7.0)
            stress = st.number_input("Stress Level (1-10)", 1, 10, 5)
            internet = st.selectbox("Internet Access", ["Yes", "No"])
            income = st.selectbox("Family Income", ["Low", "Middle", "High"])
            school_support = st.selectbox("School Support", ["Low", "Medium", "High"])
            extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"])

        submitted = st.form_submit_button("Predict Final Grade")

    if submitted:

        student_data = pd.DataFrame([{
            'attendance_percentage': attendance,
            'study_hours_per_day': study_hours,
            'previous_grade': previous_grade,
            'assessment_1_score': assessment_1,
            'assessment_2_score': assessment_2,
            'assessment_3_score': assessment_3,
            'sleep_hours_per_day': sleep_hours,
            'stress_level_1_to_10': stress,
            'internet_access': internet,
            'family_income': income,
            'school_support': school_support,
            'extracurricular_activities': extracurricular
        }])

        prediction = models["performance"].predict(student_data)[0]

        st.success(f"Predicted Final Grade: {prediction:.2f}")

        st.caption("This is an experimental prediction based on synthetic training data.")

# Dropout Prediction Section
elif page == "Dropout Prediction":

    st.header("Student Dropout Prediction")
    st.write("Enter student information to analyze dropout status and risk.")

    with st.form("dropout_form"):

        col1, col2 = st.columns(2)

        with col1:
            attendance = st.number_input("Attendance Percentage", 0.0, 100.0, 85.0, key="d_att")
            study_hours = st.number_input("Study Hours Per Day", 0.0, 24.0, 3.0, key="d_study")
            previous_grade = st.number_input("Previous Grade", 0.0, 100.0, 60.0, key="d_prev")
            assessment_1 = st.number_input("Assessment 1 Score", 0.0, 100.0, 30.0, key="d_a1")
            assessment_2 = st.number_input("Assessment 2 Score", 0.0, 100.0, 40.0, key="d_a2")
            assessment_3 = st.number_input("Assessment 3 Score", 0.0, 100.0, 40.0, key="d_a3")

        with col2:
            sleep_hours = st.number_input("Sleep Hours Per Day", 0.0, 24.0, 7.0, key="d_sleep")
            stress = st.number_input("Stress Level (1-10)", 1, 10, 5, key="d_stress")
            internet = st.selectbox("Internet Access", ["Yes", "No"], key="d_internet")
            income = st.selectbox("Family Income", ["Low", "Middle", "High"], key="d_income")
            school_support = st.selectbox("School Support", ["Low", "Medium", "High"], key="d_support")
            extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"], key="d_extra")

        submitted = st.form_submit_button("Predict Dropout Risk")

    if submitted:

        student_data = pd.DataFrame([{
            'attendance_percentage': attendance,
            'study_hours_per_day': study_hours,
            'previous_grade': previous_grade,
            'assessment_1_score': assessment_1,
            'assessment_2_score': assessment_2,
            'assessment_3_score': assessment_3,
            'sleep_hours_per_day': sleep_hours,
            'stress_level_1_to_10': stress,
            'internet_access': internet,
            'family_income': income,
            'school_support': school_support,
            'extracurricular_activities': extracurricular
        }])

        status_prediction = models["dropout_status"].predict(student_data)[0]
        risk_prediction = models["dropout_risk"].predict(student_data)[0]

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Predicted Student Status")
            st.info(str(status_prediction))

        with col2:
            st.subheader("Predicted Dropout Risk")
            st.warning(str(risk_prediction))

        st.caption("Predictions are experimental and based on synthetic training data.")

# Student Learning Groups Section
elif page == "Student Learning Groups":

    st.header("Student Learning Behaviour Analysis")
    st.write("Enter student information to identify their learning group.")

    with st.form("clustering_form"):

        col1, col2 = st.columns(2)

        with col1:
            attendance = st.number_input("Attendance Percentage", 0.0, 100.0, 85.0, key="c_att")
            study_hours = st.number_input("Study Hours Per Day", 0.0, 24.0, 3.0, key="c_study")
            previous_grade = st.number_input("Previous Grade", 0.0, 100.0, 60.0, key="c_prev")
            assessment_1 = st.number_input("Assessment 1 Score", 0.0, 100.0, 30.0, key="c_a1")
            assessment_2 = st.number_input("Assessment 2 Score", 0.0, 100.0, 40.0, key="c_a2")
            assessment_3 = st.number_input("Assessment 3 Score", 0.0, 100.0, 40.0, key="c_a3")

        with col2:
            sleep_hours = st.number_input("Sleep Hours Per Day", 0.0, 24.0, 7.0, key="c_sleep")
            stress = st.number_input("Stress Level (1-10)", 1, 10, 5, key="c_stress")
            internet = st.selectbox("Internet Access", ["Yes", "No"], key="c_internet")
            income = st.selectbox("Family Income", ["Low", "Middle", "High"], key="c_income")
            school_support = st.selectbox("School Support", ["Low", "Medium", "High"], key="c_support")
            extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"], key="c_extra")

        submitted = st.form_submit_button("Identify Learning Group")

    if submitted:

        student_data = pd.DataFrame([{
            'attendance_percentage': attendance,
            'study_hours_per_day': study_hours,
            'previous_grade': previous_grade,
            'assessment_1_score': assessment_1,
            'assessment_2_score': assessment_2,
            'assessment_3_score': assessment_3,
            'sleep_hours_per_day': sleep_hours,
            'stress_level_1_to_10': stress,
            'internet_access': internet,
            'family_income': income,
            'school_support': school_support,
            'extracurricular_activities': extracurricular
        }])

        processed_data = models["cluster_preprocessor"].transform(student_data)
        cluster = int(models["clustering"].predict(processed_data)[0])

        plan = models["support_plans"][cluster]

        st.success(f"Assigned Learning Group: {cluster}")

        st.subheader(plan["Group"])

        st.write("**Main Academic Need:**")
        st.write(plan["Main_Problem"])

        st.write("**Recommended Support Plan:**")
        st.write(plan["Support_Plan"])

        st.caption("Learning groups are based on cluster patterns, not fixed student diagnoses.")

# Early Warning System Section
elif page == "Early Warning System":

    st.header("Student Early Warning System")

    st.write(
        "Predict student dropout risk progressively as assessment results become available."
    )

    stage = st.selectbox(
        "Select Assessment Stage",
        [
            "After Assessment 1",
            "After Assessment 2",
            "After Assessment 3"
        ]
    )

    with st.form("early_warning_form"):

        col1, col2 = st.columns(2)

        with col1:
            attendance = st.number_input("Attendance Percentage", 0.0, 100.0, 85.0, key="e_att")
            study_hours = st.number_input("Study Hours Per Day", 0.0, 24.0, 3.0, key="e_study")
            previous_grade = st.number_input("Previous Grade", 0.0, 100.0, 60.0, key="e_prev")
            assessment_1 = st.number_input("Assessment 1 Score", 0.0, 100.0, 30.0, key="e_a1")

            assessment_2 = st.number_input("Assessment 2 Score", 0.0, 100.0, 40.0, key="e_a2", disabled=(stage == "After Assessment 1"))

            assessment_3 = st.number_input("Assessment 3 Score", 0.0, 100.0, 40.0, key="e_a3", disabled=(stage != "After Assessment 3"))

        with col2:
            sleep_hours = st.number_input("Sleep Hours Per Day", 0.0, 24.0, 7.0, key="e_sleep")
            stress = st.number_input("Stress Level (1-10)", 1, 10, 5, key="e_stress")
            internet = st.selectbox("Internet Access", ["Yes", "No"], key="e_internet")
            income = st.selectbox("Family Income", ["Low", "Middle", "High"], key="e_income")
            school_support = st.selectbox("School Support", ["Low", "Medium", "High"], key="e_support")
            extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"], key="e_extra")

        submitted = st.form_submit_button("Check Dropout Risk")

    if submitted:

        common_data = {
            'attendance_percentage': attendance,
            'study_hours_per_day': study_hours,
            'previous_grade': previous_grade,
            'sleep_hours_per_day': sleep_hours,
            'stress_level_1_to_10': stress,
            'internet_access': internet,
            'family_income': income,
            'school_support': school_support,
            'extracurricular_activities': extracurricular,
            'assessment_1_score': assessment_1
        }

        if stage == "After Assessment 1":
            selected_model = models["stage1"]

        elif stage == "After Assessment 2":
            selected_model = models["stage2"]
            common_data['assessment_2_score'] = assessment_2

        else:
            selected_model = models["stage3"]
            common_data['assessment_2_score'] = assessment_2
            common_data['assessment_3_score'] = assessment_3

        early_warning_data = pd.DataFrame([common_data])

        risk = selected_model.predict(early_warning_data)[0]

        st.subheader("Early Warning Result")

        if risk == "High":
            st.error("High Dropout Risk: Immediate academic support is recommended.")

        elif risk == "Medium":
            st.warning("Medium Dropout Risk: Regular monitoring and guidance are recommended.")

        else:
            st.success("Low Dropout Risk: Continue regular academic monitoring.")

        st.write("**Predicted Risk Category:**", risk)

        st.caption(
            "This experimental early warning result uses only features available at the selected assessment stage."
        )

# Feature Importance Section
elif page == "Feature Importance":

    st.header("Academic Performance Feature Importance")

    st.write(
        "The following results show how much each feature contributed "
        "to the predictive performance of the Linear Regression model."
    )

    importance_data = pd.DataFrame({
        'Feature': [
            'assessment_3_score',
            'assessment_1_score',
            'assessment_2_score',
            'previous_grade',
            'attendance_percentage',
            'sleep_hours_per_day',
            'family_income',
            'stress_level_1_to_10',
            'extracurricular_activities',
            'internet_access',
            'school_support',
            'study_hours_per_day'
        ],
        'Importance': [
            0.1864, 0.1795, 0.1347, 0.0633,
            0.0008, 0.0008, 0.0007, 0.0003,
            0.0001, 0.0001, 0.0000, -0.0003
        ]
    })

    st.subheader("Feature Importance Results")

    st.dataframe(
        importance_data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Feature Importance Chart")

    chart_data = importance_data.sort_values(
        by='Importance',
        ascending=True
    ).set_index('Feature')

    st.bar_chart(chart_data)

    st.info(
        "Assessment scores and previous grades were the most useful "
        "features in this experiment. Very small or negative values mean "
        "that shuffling a feature did not improve predictive performance."
    )

    st.caption(
        "Importance measures predictive usefulness, not proof of cause and effect. "
        "Results are based on synthetic student data."
    )

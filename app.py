
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import json
import os

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SurveyLens Dashboard",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# 2. PROJECT TITLE
# --------------------------------------------------

st.title("📊 SurveyLens")
st.subheader("Public Survey & Opinion Data Explorer")

st.markdown("""
Explore developer survey data through interactive visualizations,
statistical analysis and machine learning.

This project was developed as part of my SkillMe Data Science Internship.
""")

st.divider()

# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    if os.path.exists("survey_clean.csv"):
        file_path = "survey_clean.csv"

    elif os.path.exists("survey_clean (1).csv"):
        file_path = "survey_clean (1).csv"

    else:
        raise FileNotFoundError(
            "Survey CSV file was not found."
        )

    data = pd.read_csv(file_path)

    return data


try:
    df = load_data()

except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()


# --------------------------------------------------
# 4. DATASET SUMMARY
# --------------------------------------------------

st.header("📌 Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Responses", f"{len(df):,}")

with col2:
    st.metric("Total Columns", len(df.columns))

with col3:
    st.metric(
        "Missing Values",
        f"{df.isnull().sum().sum():,}"
    )

st.write("Preview of the cleaned survey dataset")

st.dataframe(
    df.head(10),
    use_container_width=True
)

st.divider()

# --------------------------------------------------
# 5. INTERACTIVE FILTERS
# --------------------------------------------------

st.header("🔎 Explore Survey Data")

filter_columns = [
    "Country_Clean",
    "Employment_Clean",
    "Experience_Level"
]

available_filters = [
    col for col in filter_columns if col in df.columns
]

filtered_df = df.copy()

filter_cols = st.columns(len(available_filters) or 1)

for i, column in enumerate(available_filters):

    with filter_cols[i]:

        options = sorted(
            df[column].dropna().astype(str).unique().tolist()
        )

        selected = st.multiselect(
            f"Filter by {column.replace('_Clean', '').replace('_', ' ')}",
            options=options,
            default=[]
        )

        if selected:
            filtered_df = filtered_df[
                filtered_df[column].astype(str).isin(selected)
            ]


st.write(f"Showing **{len(filtered_df):,}** filtered responses.")

# --------------------------------------------------
# 6. REMOTE WORK DISTRIBUTION
# --------------------------------------------------

st.header("📊 Remote Work Distribution")

if "RemoteWork_Clean" in filtered_df.columns:

    remote_counts = (
        filtered_df["RemoteWork_Clean"]
        .fillna("Unknown")
        .value_counts()
    )

    if len(remote_counts) > 0:

        col1, col2 = st.columns([2, 1])

        with col1:

            st.bar_chart(remote_counts)

        with col2:

            st.write("Response Distribution")

            st.dataframe(
                remote_counts.rename("Responses"),
                use_container_width=True
            )

    else:
        st.warning("No responses match the selected filters.")

else:
    st.warning("RemoteWork_Clean column not found.")

st.divider()

# --------------------------------------------------
# 7. GROUPED STATISTICAL ANALYSIS
# --------------------------------------------------

st.header("📈 Statistical Analysis")

if (
    "RemoteWork_Clean" in filtered_df.columns
    and "YearsCodePro_Num" in filtered_df.columns
):

    stats_df = filtered_df.copy()

    stats_df["YearsCodePro_Num"] = pd.to_numeric(
        stats_df["YearsCodePro_Num"],
        errors="coerce"
    )

    grouped_stats = stats_df.groupby(
        "RemoteWork_Clean"
    )["YearsCodePro_Num"].agg(
        ["count", "mean", "median", "std"]
    ).round(2)

    st.write(
        "Professional coding experience by work arrangement"
    )

    st.dataframe(
        grouped_stats,
        use_container_width=True
    )

else:
    st.info("Required statistical columns are unavailable.")

st.divider()

# --------------------------------------------------
# 8. LOAD WEEK 3 MODEL METRICS
# --------------------------------------------------

st.header("🤖 Machine Learning Performance")

if os.path.exists("model_metrics.json"):

    try:

        with open("model_metrics.json", "r") as file:
            metrics = json.load(file)

        accuracy = metrics.get("accuracy")

        if accuracy is not None:

            if accuracy <= 1:
                accuracy *= 100

            st.metric(
                "Logistic Regression Accuracy",
                f"{accuracy:.2f}%"
            )

        report = metrics.get("classification_report")

        if isinstance(report, dict):

            report_df = pd.DataFrame(report).transpose()

            st.subheader("Classification Report")

            st.dataframe(
                report_df.round(3),
                use_container_width=True
            )

        elif isinstance(report, str):

            st.subheader("Classification Report")

            st.code(report)

        # Confusion matrix

        cm = metrics.get("confusion_matrix")
        labels = metrics.get("labels")

        if cm is not None:

            st.subheader("Confusion Matrix")

            cm_df = pd.DataFrame(
                cm,
                index=labels,
                columns=labels
            )

            st.dataframe(
                cm_df,
                use_container_width=True
            )

            fig, ax = plt.subplots(figsize=(7, 5))

            image = ax.imshow(cm, cmap="Blues")

            ax.set_title("Logistic Regression Confusion Matrix")
            ax.set_xlabel("Predicted Category")
            ax.set_ylabel("Actual Category")

            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))

            ax.set_xticklabels(labels, rotation=30, ha="right")
            ax.set_yticklabels(labels)

            for i in range(len(cm)):
                for j in range(len(cm[i])):
                    ax.text(
                        j, i, str(cm[i][j]),
                        ha="center",
                        va="center"
                    )

            fig.colorbar(image, ax=ax)
            fig.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

    except Exception as e:

        st.error(f"Could not read model metrics: {e}")

else:

    st.warning(
        "model_metrics.json not found. "
        "Save your Week 3 evaluation results first."
    )

st.divider()

# --------------------------------------------------
# 9. INTERACTIVE MACHINE LEARNING PREDICTION
# --------------------------------------------------

st.header("🔮 Predict Remote Work Arrangement")

st.write("""
Enter developer details below to predict their likely
remote-work arrangement using your Week 3 Logistic Regression model.
""")

if os.path.exists("remote_work_model.pkl"):

    try:

        model = joblib.load("remote_work_model.pkl")

        required_columns = [
            "Age",
            "EdLevel",
            "YearsCodePro_Num"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:

            st.error(
                f"Missing dataset columns: {missing_columns}"
            )

        else:

            age_options = sorted(
                df["Age"].dropna().astype(str).unique().tolist()
            )

            education_options = sorted(
                df["EdLevel"].dropna().astype(str).unique().tolist()
            )

            if age_options and education_options:

                with st.form("prediction_form"):

                    age = st.selectbox(
                        "Select Age Group",
                        age_options
                    )

                    education = st.selectbox(
                        "Select Education Level",
                        education_options
                    )

                    years = st.number_input(
                        "Professional Coding Experience (Years)",
                        min_value=0.0,
                        max_value=60.0,
                        value=3.0,
                        step=1.0
                    )

                    submitted = st.form_submit_button(
                        "Predict Work Arrangement"
                    )

                if submitted:

                    input_data = pd.DataFrame({
                        "Age": [age],
                        "EdLevel": [education],
                        "YearsCodePro_Num": [years]
                    })

                    prediction = model.predict(input_data)

                    st.success(
                        f"Predicted Remote Work Arrangement: {prediction[0]}"
                    )

                    if hasattr(model, "predict_proba"):

                        probabilities = model.predict_proba(
                            input_data
                        )[0]

                        probability_df = pd.DataFrame({
                            "Category": model.classes_,
                            "Probability (%)": probabilities * 100
                        }).sort_values(
                            "Probability (%)",
                            ascending=False
                        )

                        st.subheader("Prediction Probabilities")

                        st.dataframe(
                            probability_df.round(2),
                            use_container_width=True
                        )

            else:

                st.warning(
                    "Age or education categories are unavailable."
                )

    except Exception as e:

        st.error(f"Model prediction error: {e}")

else:

    st.warning(
        "remote_work_model.pkl not found. "
        "Save your Week 3 trained model first."
    )

st.divider()

# --------------------------------------------------
# 10. DOWNLOAD FILTERED DATA
# --------------------------------------------------

st.header("📥 Download Filtered Data")

csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered CSV",
    data=csv,
    file_name="surveylens_filtered_data.csv",
    mime="text/csv"
)

# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
**SurveyLens – Public Survey & Opinion Data Explorer**

Developed using Python, Pandas, Streamlit and Scikit-learn.

SkillMe Data Science Internship | Week 04
""")

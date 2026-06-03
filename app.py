import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide"
)

model_data = joblib.load("models/stacking_model.pkl")

model = model_data["model"]
le_sex = model_data["le_sex"]
le_embarked = model_data["le_embarked"]
accuracy = model_data["accuracy"]

df = pd.read_csv("data/Titanic-Dataset.csv")

st.title("🚢 Titanic Survival Prediction using Stacking Classifier")
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        label="Model Accuracy",
        value=f"{accuracy*100:.2f}%"
    )

with col2:
    st.metric(
        label="Dataset Size",
        value=len(df)
    )

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Survival Distribution")

    fig1, ax1 = plt.subplots()

    df["Survived"].value_counts().plot(
        kind="bar",
        ax=ax1
    )

    ax1.set_xticklabels(
        ["Not Survived", "Survived"],
        rotation=0
    )

    st.pyplot(fig1)

with col2:
    st.subheader("Model Comparison")

    comparison_df = pd.DataFrame(
        {
            "Model": [
                "Decision Tree",
                "Random Forest",
                "Stacking"
            ],
            "Accuracy": [
                0.78,
                0.82,
                accuracy
            ]
        }
    )

    st.bar_chart(
        comparison_df.set_index("Model")
    )

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Age Distribution")

    fig2, ax2 = plt.subplots()

    df["Age"].fillna(
        df["Age"].mean()
    ).hist(
        bins=20,
        ax=ax2
    )

    ax2.set_xlabel("Age")

    st.pyplot(fig2)

with col2:
    st.subheader("Fare Distribution")

    fig3, ax3 = plt.subplots()

    df["Fare"].hist(
        bins=20,
        ax=ax3
    )

    ax3.set_xlabel("Fare")

    st.pyplot(fig3)

st.markdown("---")

st.subheader("Correlation Heatmap")

numeric_df = df.select_dtypes(
    include=np.number
)

corr = numeric_df.corr()

fig4, ax4 = plt.subplots(
    figsize=(10, 6)
)

heatmap = ax4.imshow(
    corr,
    aspect="auto"
)

ax4.set_xticks(
    range(len(corr.columns))
)

ax4.set_yticks(
    range(len(corr.columns))
)

ax4.set_xticklabels(
    corr.columns,
    rotation=90
)

ax4.set_yticklabels(
    corr.columns
)

fig4.colorbar(heatmap)

st.pyplot(fig4)

st.markdown("---")

st.header("🔮 Predict Passenger Survival")

col1, col2, col3 = st.columns(3)

with col1:
    pclass = st.selectbox(
        "Passenger Class",
        [1, 2, 3]
    )

    sex = st.selectbox(
        "Sex",
        ["male", "female"]
    )

with col2:
    age = st.slider(
        "Age",
        1,
        80,
        25
    )

    fare = st.number_input(
        "Fare",
        min_value=0.0,
        value=50.0
    )

with col3:
    sibsp = st.number_input(
        "Siblings/Spouses",
        min_value=0,
        value=0
    )

    parch = st.number_input(
        "Parents/Children",
        min_value=0,
        value=0
    )

embarked = st.selectbox(
    "Embarked",
    ["C", "Q", "S"]
)

if st.button("Predict Survival"):

    sex_val = le_sex.transform(
        [sex]
    )[0]

    emb_val = le_embarked.transform(
        [embarked]
    )[0]

    input_data = [[
        pclass,
        sex_val,
        age,
        sibsp,
        parch,
        fare,
        emb_val
    ]]

    prediction = model.predict(
        input_data
    )[0]

    probability = model.predict_proba(
        input_data
    )[0]

    st.markdown("---")

    if prediction == 1:
        st.success(
            "Passenger Survived"
        )
    else:
        st.error(
            "Passenger Did Not Survive"
        )

    st.subheader(
        "Prediction Probability"
    )

    prob_df = pd.DataFrame(
        {
            "Class": [
                "Not Survived",
                "Survived"
            ],
            "Probability": probability
        }
    )

    st.bar_chart(
        prob_df.set_index("Class")
    )

st.markdown("---")

st.subheader("Dataset Preview")

st.dataframe(
    df.head(20),
    use_container_width=True
)

st.subheader("Dataset Statistics")

st.dataframe(
    df.describe(),
    use_container_width=True
)
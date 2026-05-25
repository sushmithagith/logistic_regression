import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Salary Prediction App",
    layout="wide"
)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.title("Salary Prediction using Logistic Regression")

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

df = pd.read_csv("Salary.csv")

# ---------------------------------------------------
# CREATE BINARY TARGET
# ---------------------------------------------------

df['SalaryCategory'] = np.where(df['Salary'] > 80000, 1, 0)

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

model = joblib.load("salary_logistic_model.pkl")

# ---------------------------------------------------
# FEATURE SELECTION & SPLIT (for evaluation)
# ---------------------------------------------------

X = df[['YearsExperience']]
Y = df['SalaryCategory']

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

Y_pred = model.predict(X_test)

# ---------------------------------------------------
# HEATMAP
# ---------------------------------------------------

st.header("Correlation Heatmap")

corr = df[['YearsExperience', 'Salary', 'SalaryCategory']].corr()

fig, ax = plt.subplots(figsize=(6, 4))

sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)

st.pyplot(fig)

# ---------------------------------------------------
# HISTOGRAM
# ---------------------------------------------------

st.header("Histogram")

fig_hist, axes = plt.subplots(1, 2, figsize=(10, 4))
df['YearsExperience'].hist(ax=axes[0])
axes[0].set_title("YearsExperience")
df['Salary'].hist(ax=axes[1])
axes[1].set_title("Salary")
plt.tight_layout()

st.pyplot(fig_hist)

# ---------------------------------------------------
# SCATTER PLOT
# ---------------------------------------------------

st.header("Scatter Plot")

fig2, ax2 = plt.subplots(figsize=(8, 5))

sns.scatterplot(
    x='YearsExperience',
    y='Salary',
    hue='SalaryCategory',
    data=df,
    palette={0: 'blue', 1: 'red'},
    ax=ax2
)

ax2.set_title("YearsExperience vs Salary (colored by category)")
ax2.axhline(80000, color='green', linestyle='--', label='Threshold (80k)')
ax2.legend()

st.pyplot(fig2)

# ---------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------

st.header("Model Evaluation")

accuracy = accuracy_score(Y_test, Y_pred)
st.metric("Accuracy", f"{accuracy * 100:.2f}%")

st.subheader("Classification Report")
report = classification_report(Y_test, Y_pred, output_dict=True)
st.dataframe(pd.DataFrame(report).transpose())

st.subheader("Confusion Matrix")
cm = confusion_matrix(Y_test, Y_pred)
fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Pred 0', 'Pred 1'],
    yticklabels=['Actual 0', 'Actual 1'],
    ax=ax_cm
)
st.pyplot(fig_cm)

# ---------------------------------------------------
# ACTUAL VS PREDICTED
# ---------------------------------------------------

st.header("Actual vs Predicted")

comparison = pd.DataFrame({
    'Actual Category':    Y_test.values,
    'Predicted Category': Y_pred
})

st.dataframe(comparison.head(10))

# ---------------------------------------------------
# SIGMOID CURVE  (fixed)
# ---------------------------------------------------

st.header("Logistic Regression Sigmoid Curve")

fig3, ax3 = plt.subplots(figsize=(8, 5))

ax3.scatter(
    df['YearsExperience'],
    df['SalaryCategory'],
    color='blue',
    label='Data points'
)

X_sorted = np.sort(df['YearsExperience'])
X_sorted_df = pd.DataFrame({'YearsExperience': X_sorted})

# Safely find column index for class 1 regardless of dtype
pos_class_idx = [str(c) for c in model.classes_].index('1')
y_prob = model.predict_proba(X_sorted_df)[:, pos_class_idx]

ax3.plot(X_sorted, y_prob, color='red', linewidth=2, label='Sigmoid curve')
ax3.set_xlabel("YearsExperience")
ax3.set_ylabel("Probability (Salary > 80000)")
ax3.set_title("Logistic Regression Sigmoid Curve")
ax3.legend()

st.pyplot(fig3)

# ---------------------------------------------------
# MODEL PARAMETERS
# ---------------------------------------------------

st.header("Model Parameters")
st.write("Intercept:", model.intercept_[0])
st.write("Coefficient (YearsExperience):", model.coef_[0][0])

# ---------------------------------------------------
# SIDEBAR — USER INPUT
# ---------------------------------------------------

st.sidebar.header("Predict Salary Category")

experience = st.sidebar.slider(
    "Years of Experience",
    float(df['YearsExperience'].min()),
    float(df['YearsExperience'].max()),
    5.0
)

input_data = pd.DataFrame({'YearsExperience': [experience]})

prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0][pos_class_idx]

# ---------------------------------------------------
# DISPLAY PREDICTION
# ---------------------------------------------------

st.header("Salary Category Prediction")

label = "Above ₹80,000" if prediction == 1 else "Below ₹80,000"
color = "green" if prediction == 1 else "orange"

st.success(f"Predicted Category: **{label}**")
st.info(f"Probability of being above ₹80,000: **{probability * 100:.1f}%**")
import streamlit as st
import joblib
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gdown
import os

# ===============================
# Download model files if missing
# ===============================

MODEL_FILE = "spam_model.pkl"
VECTORIZER_FILE = "vectorizer.pkl"

MODEL_ID = "1wPk_p1a3MF14mchuEJyP9Xnhl0c3i-sE"
VECTORIZER_ID = "1Kt1HU9MDynj9ctW2U3FlzUlChdkWbEz-"

if not os.path.exists(MODEL_FILE):
    gdown.download(
        f"https://drive.google.com/uc?id={MODEL_ID}",
        MODEL_FILE,
        quiet=False
    )

if not os.path.exists(VECTORIZER_FILE):
    gdown.download(
        f"https://drive.google.com/uc?id={VECTORIZER_ID}",
        VECTORIZER_FILE,
        quiet=False
    )

# ===============================
# Load Model
# ===============================

model = joblib.load(MODEL_FILE)
vectorizer = joblib.load(VECTORIZER_FILE)

# ===============================
# Load Metrics
# ===============================

with open("metrics.json", "r") as f:
    metrics = json.load(f)

cm = np.load("confusion_matrix.npy")

# ===============================
# UI
# ===============================

st.title("📧 Email Spam Detection System")

st.write("Enter an email message to check if it is spam or legitimate.")

# Email Input
email_text = st.text_area("Enter Email Text")

if st.button("Check Email"):

    email_vec = vectorizer.transform([email_text])
    prediction = model.predict(email_vec)

    if prediction[0] == 1:
        st.error("⚠️ This email is SPAM")
    else:
        st.success("✅ This email is NOT spam")

# ===============================
# Model Performance
# ===============================

st.subheader("📊 Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
col2.metric("Precision", f"{metrics['precision']*100:.2f}%")
col3.metric("Recall", f"{metrics['recall']*100:.2f}%")
col4.metric("F1 Score", f"{metrics['f1_score']*100:.2f}%")

# ===============================
# Confusion Matrix
# ===============================

st.subheader("Confusion Matrix")

fig, ax = plt.subplots()

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)
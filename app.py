import streamlit as st
import pickle
import numpy as np

# -------------------- Page Config --------------------
st.set_page_config(
    page_title="Exam Cheating Detector",
    page_icon="🧠",
    layout="centered"
)

# -------------------- Load Model --------------------
with open("cheating_model.pkl", "rb") as file:
    model = pickle.load(file)

# -------------------- Custom Styling --------------------
st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .title {
        text-align: center;
        color: #2c3e50;
    }
    .result-box {
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        font-size: 20px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------- Title --------------------
st.markdown("<h1 class='title'>🧠 Exam Cheating Risk Detector</h1>", unsafe_allow_html=True)
st.write("### Enter Student Behavior Details 👇")

# -------------------- Input Fields --------------------
tab_switches = st.slider("🔄 Number of Tab Switches", 0, 10, 1)
time_taken = st.slider("⏱ Time Taken (minutes)", 30, 200, 100)
copy_paste = st.selectbox("📋 Copy-Paste Used?", ["No", "Yes"])
fullscreen_exit = st.slider("🖥 Fullscreen Exits", 0, 5, 0)
mouse_movement = st.slider("🖱 Mouse Movement Level", 10, 100, 50)

# Convert categorical to numeric
copy_paste = 1 if copy_paste == "Yes" else 0

# -------------------- Predict Button --------------------
if st.button("🚀 Predict Cheating"):

    input_data = np.array([[tab_switches, time_taken, copy_paste, fullscreen_exit, mouse_movement]])
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.markdown("<div class='result-box' style='background-color:#ff4d4d; color:white;'>⚠️ Cheating Detected</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='result-box' style='background-color:#2ecc71; color:white;'>✅ Not Cheating</div>", unsafe_allow_html=True)

# -------------------- Footer --------------------
st.markdown("---")
st.markdown("Developed using Machine Learning ❤️")
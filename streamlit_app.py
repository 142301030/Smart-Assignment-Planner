
import streamlit as st
import json, os
from src.extract_intent import predict_category

st.set_page_config(page_title="Smart Assignment Planner — Intent Demo", layout="centered")

st.title("📧 Email Intent Classifier — Demo")
st.markdown("Paste an email (or short message) and click **Classify**.")

email_text = st.text_area("Email text", height=300, value="Hi — please send the monthly report by Friday.")

if st.button("Classify"):
    with st.spinner("Running model..."):
        res = predict_category(email_text)
    st.subheader("Result")
    st.json(res)

st.markdown("---")
st.markdown("### Batch demo (sample emails)")
samples = [
    "Please submit the final project report by Nov 8.",
    "Happy birthday! Let's party tonight :)",
    "Following up on the invoice I sent last week.",
    "Please review attached performance metrics report."
]
if st.button("Run batch demo"):
    out = []
    for s in samples:
        r = predict_category(s)
        out.append({"text": s, "prediction": r})
    st.write(out)

st.markdown("---")
st.markdown("#### Notes")
st.write(
    "- This demo uses your fine-tuned model saved in `intent_lora/` or `models/intent_model`.
"
    "- If the model folder is missing, update `src/extract_intent.py` to point to the right path."
)

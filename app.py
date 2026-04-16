import streamlit as st
from transformers import pipeline

classifier = pipeline("sentiment-analysis")

st.set_page_config(page_title="Sentiment Analyzer", layout="centered")

st.title("Sentiment Analysis using BERT")

text = st.text_area("Enter your text")

if st.button("Analyze"):
    if text.strip() != "":
        result = classifier(text)[0]
        st.write("Sentiment:", result['label'])
        st.write("Confidence:", result['score'])
    else:
        st.write("Please enter some text")

st.subheader("Sample Test")

samples = [
    "This product is amazing",
    "Worst experience ever",
    "It is okay, not great"
]

for s in samples:
    if st.button(s):
        result = classifier(s)[0]
        st.write(s, "->", result['label'], result['score'])
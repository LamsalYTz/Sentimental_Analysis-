import streamlit as st
import pickle

# Load model & vectorizer
model = pickle.load(open("../models/sentiment_model.pkl", "rb"))
tfidf = pickle.load(open("../models/tfidf.pkl", "rb"))

st.title("🎬 Movie Review Sentiment Analyzer")

user_input = st.text_area("Enter your movie review:")

if st.button("Analyze Sentiment"):
    vector = tfidf.transform([user_input])
    prediction = model.predict(vector)

    if prediction[0] == 1:
        st.success("✅ Positive Review 😊")
    else:
        st.error("❌ Negative Review 😡")

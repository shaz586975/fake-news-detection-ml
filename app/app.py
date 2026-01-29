import streamlit as st
import joblib
import re
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))

# Load model and vectorizer
model = joblib.load("../model/fake_news_model.pkl")
vectorizer = joblib.load("../model/tfidf_vectorizer.pkl")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

st.title("📰 Fake News Detection System")
st.write("Enter a social media news article below:")

user_input = st.text_area("News Text")

if st.button("Check News"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        cleaned = clean_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        probability = model.predict_proba(vectorized).max()

        label = "REAL NEWS ✅" if prediction == 1 else "FAKE NEWS ❌"

        st.subheader("Prediction Result")
        st.write(label)
        st.write(f"Confidence Score: {probability*100:.1f}%")



import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

st.set_page_config(page_title="AI Resume Screening System")

st.title("📄 AI Resume Screening System")
st.write("Match a resume against a job description using NLP & ML")

# Inputs
resume_text = st.text_area("Paste Resume Text Here")
job_text = st.text_area("Paste Job Description Here")

if st.button("Analyze Resume"):
    if resume_text and job_text:
        resume_clean = clean_text(resume_text)
        job_clean = clean_text(job_text)

        # TF-IDF Vectorization
        vectorizer = TfidfVectorizer(stop_words='english')
        vectors = vectorizer.fit_transform([resume_clean, job_clean])

        # Similarity Score
        similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
        match_percentage = round(similarity * 100, 2)

        # Skill Gap Analysis
        resume_words = set(resume_clean.split())
        job_words = set(job_clean.split())
        missing_skills = job_words - resume_words

        st.success(f"✅ Resume Match Score: {match_percentage}%")

        st.subheader("❌ Missing Skills")
        if missing_skills:
            st.write(", ".join(list(missing_skills)[:15]))
        else:
            st.write("No major skills missing 🎉")

    else:
        st.warning("⚠️ Please enter both resume and job description")

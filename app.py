import re
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# Page setup
st.set_page_config(
    page_title="AI Resume Matcher", page_icon="🎯", layout="centered"
)
st.title("🎯 AI Resume-to-Job Description Matcher")
st.write(
    "Upload your resume (or paste text) and compare it against any job"
    " description using NLP."
)


# Helper functions
def extract_text_from_pdf(uploaded_file):
  reader = PdfReader(uploaded_file)
  text = ""
  for page in reader.pages:
    extracted = page.extract_text()
    if extracted:
      text += extracted + "\n"
  return text


def clean_text(text):
  text = text.lower()
  text = re.sub(r"[^a-z0-9\s+#]", " ", text)
  text = re.sub(r"\s+", " ", text).strip()
  return text


# Common filler words to ignore in keyword suggestions
FILLER_WORDS = {
    "looking",
    "strong",
    "plus",
    "using",
    "required",
    "experience",
    "skills",
    "ability",
    "knowledge",
    "good",
    "work",
    "working",
    "role",
    "team",
    "level",
    "entry",
    "building",
    "years",
    "preferred",
    "must",
}


def analyze_match(resume_text, jd_text):
  vectorizer = TfidfVectorizer(stop_words="english")
  tfidf_matrix = vectorizer.fit_transform([resume_text, jd_text])

  similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
  match_percentage = round(similarity * 100, 2)

  feature_names = vectorizer.get_feature_names_out()
  jd_vector = tfidf_matrix[1].toarray()[0]
  resume_vector = tfidf_matrix[0].toarray()[0]

  matched_keywords = []
  missing_keywords = []

  for idx, word in enumerate(feature_names):
    if jd_vector[idx] > 0 and word not in FILLER_WORDS and len(word) > 1:
      if resume_vector[idx] > 0:
        matched_keywords.append(word)
      else:
        missing_keywords.append(word)

  return match_percentage, matched_keywords, missing_keywords


# User Interface
st.subheader("1. Provide Your Resume")
uploaded_pdf = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
pasted_resume = st.text_area(
    "Or paste your resume text directly (useful if your PDF is"
    " image-based):",
    height=150,
)

st.subheader("2. Paste the Job Description")
job_description = st.text_area(
    "Paste the target job description here:", height=180
)

if st.button("Analyze Match 🚀", type="primary"):
  resume_raw = ""
  if uploaded_pdf is not None:
    resume_raw = extract_text_from_pdf(uploaded_pdf)
  elif pasted_resume.strip():
    resume_raw = pasted_resume

  if not resume_raw.strip():
    st.error(
        "⚠️ No readable text found! If you uploaded a Canva/image PDF,"
        " please paste your resume text in the box above."
    )
  elif not job_description.strip():
    st.warning("⚠️ Please paste a job description to compare against.")
  else:
    cleaned_res = clean_text(resume_raw)
    cleaned_jd = clean_text(job_description)
    score, matched, missing = analyze_match(cleaned_res, cleaned_jd)

    st.divider()
    st.metric(label="Overall ATS Match Score", value=f"{score}%")
    st.progress(min(int(score), 100))

    col1, col2 = st.columns(2)
    with col1:
      st.success(f"✅ Matched Keywords ({len(matched)})")
      st.write(", ".join(matched) if matched else "None found")
    with col2:
      st.warning(f"⚠️ Missing Keywords ({len(missing)})")
      st.write(", ".join(missing) if missing else "None missing!")

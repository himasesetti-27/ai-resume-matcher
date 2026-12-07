# 🎯 AI Resume-to-Job Description Matcher

An end-to-end Natural Language Processing (NLP) web application that evaluates how well a candidate's resume aligns with a target job description, calculates an ATS match score, and highlights missing technical keywords.

🔗 **Live Demo:** [Try the App Here](https://ai-resume-matcher-fvs6ukunk5wf3qtgbc9hkc.streamlit.app)

## 🛠️ Tech Stack
* **Language:** Python
* **Machine Learning / NLP:** Scikit-Learn (`TfidfVectorizer`, `cosine_similarity`), Regular Expressions (`re`)
* **PDF Parsing:** `pypdf`
* **Frontend & Deployment:** Streamlit, Streamlit Community Cloud

## ⚙️ How It Works
1. **Text Extraction & Cleaning:** Extracts text from uploaded PDF resumes (with a direct text-paste fallback for image-based PDFs) and normalizes text while preserving technical symbols (`C++`, `C#`).
2. **TF-IDF Vectorization:** Converts the resume and job description into numerical vectors weighted by term importance while filtering out English stop-words and generic filler words.
3. **Cosine Similarity & Gap Analysis:** Computes the cosine similarity angle between vectors to produce a percentage match score and generates side-by-side lists of matched and missing keywords.# ai-resume-matcher

# TalentLens AI — Resume Screening & Matching System

A polished Streamlit application that extracts resume text, detects skills, compares a resume with a job description, and produces a match report.

## Features
- Upload PDF, DOCX, or TXT resumes
- Paste a job description or load the sample AI Engineer JD
- Skill extraction with NLP-style text matching and categorized skill dictionary
- Skill matching and missing-skill analysis
- TF-IDF cosine similarity with optional Sentence Transformer embeddings
- Hybrid score: 65% skill coverage + 35% text similarity
- Interactive charts and downloadable TXT report

## Run on Windows
1. Install Python 3.10 or newer.
2. Extract the ZIP.
3. Open Command Prompt in the project folder.
4. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Start the app:

```bash
streamlit run app.py
```

Streamlit will show a local URL, usually `http://localhost:8501`, and often open your browser automatically.

## Sentence Transformers
The app attempts to load `sentence-transformers/all-MiniLM-L6-v2` for semantic similarity. The first run may download the model and require internet access. If it cannot load, the app automatically falls back to TF-IDF.

## How the score works
- **Skill coverage** = matched job-description skills / detected job-description skills × 100
- **Text similarity** = cosine similarity between TF-IDF vectors or Sentence Transformer embeddings
- **Hybrid score** = 65% skill coverage + 35% text similarity

This is a portfolio/demo screening aid, not a validated hiring assessment. Skill extraction uses a curated vocabulary and may miss synonyms, abbreviations, or skills expressed indirectly. Review results manually and never add skills you do not genuinely have.

## Suggested demo
Try the sample AI Engineer job description and upload a resume containing skills such as Python, NLP, TF-IDF, Sentence Transformers, Streamlit, scikit-learn, and pandas.

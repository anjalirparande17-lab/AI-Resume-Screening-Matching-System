import re
import io
import html
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="TalentLens | AI Resume Matcher", page_icon="🎯", layout="wide")

SKILLS = {
    "Programming": ["python","java","c++","sql","javascript","r","c"],
    "AI & Machine Learning": ["machine learning","deep learning","artificial intelligence","scikit-learn","tensorflow","pytorch","keras","neural networks"],
    "NLP": ["nlp","natural language processing","text mining","tokenization","stemming","lemmatization","named entity recognition","ner","sentiment analysis","tf-idf","tfidf","sentence transformer","sentence transformers","transformers","bert","word2vec","embeddings","rag","langchain"],
    "Data & Analytics": ["pandas","numpy","matplotlib","seaborn","power bi","tableau","excel","data analysis","data visualization","statistics"],
    "Deployment & Tools": ["streamlit","flask","fastapi","docker","git","github","aws","azure","gcp","mlflow","jupyter","opencv","roboflow"]
}
ALL_SKILLS = sorted({s for group in SKILLS.values() for s in group}, key=len, reverse=True)

def read_resume(upload):
    raw = upload.getvalue()
    name = upload.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw))
        return "\\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".docx"):
        doc = Document(io.BytesIO(raw))
        return "\\n".join(p.text for p in doc.paragraphs) + "\\n" + "\\n".join(" | ".join(c.text for c in row.cells) for t in doc.tables for row in t.rows)
    if name.endswith(".txt"):
        return raw.decode("utf-8", errors="ignore")
    raise ValueError("Please upload a PDF, DOCX, or TXT file.")

def extract_skills(text):
    t = text.lower()
    found = []
    for skill in ALL_SKILLS:
        pattern = r"(?<![a-z0-9+#])" + re.escape(skill) + r"(?![a-z0-9+#])"
        if re.search(pattern, t):
            found.append(skill)
    return found

def semantic_score(resume, jd):
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        emb = model.encode([resume, jd], normalize_embeddings=True)
        return float(cosine_similarity([emb[0]], [emb[1]])[0][0]), "Sentence Transformer"
    except Exception:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2), max_features=5000)
        matrix = vec.fit_transform([resume, jd])
        return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0]), "TF-IDF fallback"

def pill(skill, color="#e8f1ff"):
    return f'<span style="display:inline-block;background:{color};color:#183153;padding:7px 12px;border-radius:20px;margin:4px;font-size:13px;font-weight:600">{html.escape(skill)}</span>'

st.markdown("""
<style>
.stApp{background:linear-gradient(135deg,#f6f8ff 0%,#f8fbff 55%,#eef5ff 100%)}
.block-container{padding-top:1.6rem;max-width:1250px}
.hero{padding:30px 34px;border-radius:24px;background:linear-gradient(115deg,#101c3a,#254f91);color:white;margin-bottom:22px;box-shadow:0 12px 35px #152d551c}
.hero h1{font-size:34px;margin:0 0 8px 0;color:white}.hero p{color:#dce8ff;margin:0;font-size:16px}
.panel{background:white;border:1px solid #e7ecf5;border-radius:18px;padding:20px 22px;box-shadow:0 8px 24px #20385b0b}
.metric{background:white;border:1px solid #e5ebf5;border-radius:18px;padding:18px;text-align:center}
.metric b{font-size:28px;color:#173d75}.metric span{display:block;color:#64748b;font-size:13px;margin-top:4px}
.section-title{font-size:21px;font-weight:750;color:#182b4b;margin:8px 0 12px}
div.stButton>button{border-radius:12px;font-weight:700;padding:0.65rem 1rem}
.small-note{color:#64748b;font-size:12px}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🎯 TalentLens AI</h1><p>Intelligent resume screening · NLP skill extraction · Job-fit insights</p><p style="margin-top:14px;font-size:13px">Upload a resume, paste a job description, and discover the strengths and skill gaps in seconds.</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ⚙️ Matching settings")
    scoring = st.selectbox("Matching method", ["Hybrid: skills + text similarity", "Skills only", "Text similarity only"])
    threshold = st.slider("Strong match threshold", 40, 90, 70)
    st.markdown("---")
    st.markdown("**Supported files**")
    st.write("PDF · DOCX · TXT")
    st.caption("Sentence Transformers are optional. TF-IDF is used if the model is unavailable.")

left, right = st.columns([0.95,1.05], gap="large")
with left:
    st.markdown('<div class="section-title">1. Upload your resume</div>', unsafe_allow_html=True)
    resume_file = st.file_uploader("Choose your resume", type=["pdf","docx","txt"], help="PDF, Word DOCX, or plain text.")
    st.markdown('<div class="section-title" style="margin-top:24px">2. Add the job description</div>', unsafe_allow_html=True)
    jd = st.text_area("Paste job description", height=260, placeholder="Example: We are looking for an AI Engineer with Python, NLP, TF-IDF, Sentence Transformers, machine learning, and Streamlit experience...")
    sample = st.button("✨ Load sample AI Engineer job description", use_container_width=True)
    if sample:
        st.session_state["sample_jd"] = """AI Engineer / NLP Developer

We are seeking an AI Engineer with strong Python programming and machine learning knowledge. The candidate should have hands-on experience in Natural Language Processing (NLP), text preprocessing, TF-IDF, embeddings, Sentence Transformers, and transformer models such as BERT. Experience with scikit-learn, pandas, NumPy, Streamlit, Flask or FastAPI, Git, and deploying ML applications is preferred. Candidates should understand model evaluation, cosine similarity, data cleaning, and building interactive AI applications."""
        st.rerun()
    if "sample_jd" in st.session_state:
        jd = st.session_state["sample_jd"]
        st.text_area("Sample job description loaded", value=jd, height=120, disabled=True)

with right:
    st.markdown('<div class="section-title">3. What TalentLens analyzes</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("**NLP-powered resume understanding**")
    st.write("Extracts text from your resume and identifies technical skills using a curated skill dictionary.")
    st.markdown("**Job relevance scoring**")
    st.write("Compares resume and job-description language with TF-IDF or Sentence Transformer embeddings.")
    st.markdown("**Actionable skill-gap report**")
    st.write("Highlights matched skills, missing skills, and practical keywords to add when they genuinely reflect your experience.")
    st.markdown("**Interactive results**")
    st.write("Visual match score, skill coverage, categorized skills, and downloadable analysis report.")
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("")
    st.info("Tip: Use a detailed job description with responsibilities and required skills for a more meaningful comparison.")

analyze = st.button("🚀 Analyze resume & match job", type="primary", use_container_width=True)

if analyze:
    if not resume_file or not jd.strip():
        st.error("Please upload a resume and enter a job description.")
    else:
        try:
            resume_text = read_resume(resume_file)
            if len(resume_text.strip()) < 40:
                st.error("Very little text could be extracted. If this is a scanned PDF, run OCR or upload a text-based PDF/DOCX.")
                st.stop()
            rskills, jskills = extract_skills(resume_text), extract_skills(jd)
            matched = [s for s in jskills if s in rskills]
            missing = [s for s in jskills if s not in rskills]
            coverage = len(matched)/len(jskills)*100 if jskills else 0
            sim, method = semantic_score(resume_text, jd)
            if scoring == "Skills only":
                score = coverage
            elif scoring == "Text similarity only":
                score = sim*100
            else:
                score = 0.65*coverage + 0.35*sim*100
            score = round(score)
            st.session_state["analysis"] = dict(score=score, coverage=coverage, sim=sim, method=method, matched=matched, missing=missing, rskills=rskills, jskills=jskills, resume_text=resume_text, jd=jd, filename=resume_file.name)
        except Exception as e:
            st.error(f"Could not analyze this file: {e}")

if "analysis" in st.session_state:
    a=st.session_state["analysis"]
    st.markdown("---")
    st.markdown('<div class="section-title">📊 Your resume match report</div>', unsafe_allow_html=True)
    c1,c2,c3,c4=st.columns(4)
    for col,val,label in [(c1,f"{a['score']}%","Overall match"),(c2,f"{len(a['matched'])}","Matched skills"),(c3,f"{len(a['missing'])}","Missing skills"),(c4,f"{a['sim']*100:.1f}%","Text similarity")]:
        col.markdown(f'<div class="metric"><b>{val}</b><span>{label}</span></div>',unsafe_allow_html=True)
    st.markdown("")
    g1,g2=st.columns([0.8,1.2])
    with g1:
        fig=go.Figure(go.Indicator(mode="gauge+number",value=a["score"],number={"suffix":"%","font":{"size":36}},gauge={"axis":{"range":[0,100]},"bar":{"color":"#2b65b1"},"steps":[{"range":[0,40],"color":"#fee2e2"},{"range":[40,70],"color":"#fef3c7"},{"range":[70,100],"color":"#dcfce7"}]}))
        fig.update_layout(height=260,margin=dict(l=20,r=20,t=30,b=10),paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)
        if a["score"]>=threshold: st.success("Strong match based on your selected threshold.")
        else: st.warning("There are gaps worth reviewing before applying.")
    with g2:
        st.markdown("#### Skill coverage")
        fig2=go.Figure(go.Bar(x=["Matched","Missing"],y=[len(a["matched"]),len(a["missing"])],text=[len(a["matched"]),len(a["missing"])],textposition="auto"))
        fig2.update_layout(height=260,showlegend=False,yaxis_title="Number of skills",margin=dict(l=20,r=20,t=30,b=20),paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2,use_container_width=True)
        st.caption(f"Text comparison method: {a['method']} · Hybrid score weights skill coverage 65% and text similarity 35%.")
    st.markdown("### 🟢 Skills found in your resume")
    if a["matched"]:
        st.markdown("".join(pill(s,"#dcfce7") for s in a["matched"]),unsafe_allow_html=True)
    else: st.write("No job-description skills were detected in the resume.")
    st.markdown("### 🟠 Skills not detected")
    if a["missing"]:
        st.markdown("".join(pill(s,"#ffedd5") for s in a["missing"]),unsafe_allow_html=True)
        st.caption("These terms were not detected. Add them only if you genuinely have the skill or experience.")
    else: st.success("All detected job-description skills were found in the resume.")
    st.markdown("### 🧩 Extracted resume skills by category")
    for category, skills in SKILLS.items():
        present=[s for s in skills if s in a["rskills"]]
        if present:
            with st.expander(f"{category} · {len(present)} skills", expanded=True):
                st.markdown("".join(pill(s) for s in present),unsafe_allow_html=True)
    st.markdown("### 💡 Recommended next steps")
    if a["missing"]:
        st.write("1. Review the missing skills and identify which ones you have actually used.")
        st.write("2. Add truthful examples in your project or experience descriptions, not just a keyword list.")
        st.write("3. Tailor your summary and project bullets to the role's responsibilities.")
    else:
        st.write("Your resume contains all skills detected in this job description. Improve impact by adding measurable project outcomes.")
    report = f"""TALENTLENS AI - RESUME MATCH REPORT
Resume: {a['filename']}
Overall match: {a['score']}%
Skill coverage: {a['coverage']:.1f}%
Text similarity: {a['sim']*100:.1f}% ({a['method']})

MATCHED SKILLS:
{', '.join(a['matched']) or 'None'}

SKILLS NOT DETECTED:
{', '.join(a['missing']) or 'None'}

ALL EXTRACTED RESUME SKILLS:
{', '.join(a['rskills']) or 'None'}

Note: This is an automated screening aid, not a hiring decision. Keyword absence does not prove lack of ability.
"""
    st.download_button("⬇️ Download report (TXT)",report,file_name="talentlens_resume_match_report.txt",mime="text/plain",use_container_width=True)
    st.caption("Privacy: this demo processes the uploaded resume during the app session. Do not upload sensitive documents to a public deployment.")

st.markdown("---")
st.markdown("<div style='text-align:center;color:#718096;font-size:12px'>TalentLens AI · Resume screening & job matching prototype · Built with Streamlit + NLP</div>",unsafe_allow_html=True)

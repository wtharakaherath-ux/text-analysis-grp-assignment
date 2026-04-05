import streamlit as st
import pandas as pd
import torch
import re
import nltk
import plotly.express as px
import plotly.graph_objects as go
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter
import hashlib
import json
import os
from datetime import datetime

# ------------------------- NLTK -------------------------
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize

# ------------------------- User DB -------------------------
USER_DB_FILE = "users.json"
HISTORY_DB_FILE = "user_history.json"

def load_users():
    if os.path.exists(USER_DB_FILE):
        with open(USER_DB_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_users(users):
    with open(USER_DB_FILE, 'w') as f:
        json.dump(users, f)

def load_history():
    if os.path.exists(HISTORY_DB_FILE):
        with open(HISTORY_DB_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_history(history):
    with open(HISTORY_DB_FILE, 'w') as f:
        json.dump(history, f)

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def authenticate_user(email, password):
    users = load_users()
    if email in users and users[email]['password'] == hash_password(password):
        return True
    return False

def register_user(email, password, display_name):
    users = load_users()
    if email in users:
        return False
    users[email] = {
        'password': hash_password(password),
        'display_name': display_name,
        'created_at': datetime.now().isoformat(),
        'avatar': None
    }
    save_users(users)
    return True

def save_user_history(email, history_entry):
    history = load_history()
    if email not in history:
        history[email] = []
    history[email].append({
        **history_entry,
        'timestamp': datetime.now().isoformat()
    })
    history[email] = history[email][-50:]
    save_history(history)

def get_user_history(email):
    history = load_history()
    return history.get(email, [])

# ------------------------- Page Config -------------------------
st.set_page_config(
    page_title="Daily Mirror News Analyser",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------- Session State -------------------------
if 'page' not in st.session_state:
    st.session_state['page'] = 'home'
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'current_user' not in st.session_state:
    st.session_state.current_user = None
if 'user_display_name' not in st.session_state:
    st.session_state.user_display_name = None

# ------------------------- Custom CSS -------------------------
st.markdown("""
<style>
    /* Global background - purple black gradient */
    .stApp {
        background: linear-gradient(135deg, #0a0a0a 0%, #1a0b2e 50%, #2d1b4e 100%) !important;
    }
    
    /* Force Comic Sans on everything except where overridden */
    html, body, .stApp, div, p, h1, h2, h3, h4, h5, h6, span, label, .stMarkdown, 
    .stButton, .stTextInput, .stTextArea, .stSelectbox, .stRadio, .stMetric, 
    [data-testid="stSidebar"], .card, .feature-card, .step-box, .np-card, 
    .history-entry, .auth-card {
        font-family: 'Comic Neue', 'Comic Sans MS', 'Chalkboard SE', 'Comic Sans', cursive !important;
    }
    
    /* App name style: italic Comic Sans */
    .app-name-italic {
        font-family: 'Comic Neue', 'Comic Sans MS', 'Chalkboard SE', 'Comic Sans', cursive !important;
        font-style: italic !important;
        font-weight: 700;
        letter-spacing: 1px;
    }
    
    /* Sidebar gradient */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a0a0a 0%, #1a0b2e 100%) !important;
        border-right: 1px solid #3a2a5a;
    }
    
    /* Hero section */
    .hero-section {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #0f3460 100%);
        border-radius: 24px;
        padding: 4rem 3rem;
        text-align: center;
        border: 1px solid #667eea;
        box-shadow: 0 20px 60px rgba(102,126,234,0.15);
        margin-bottom: 2.5rem;
        position: relative;
        overflow: hidden;
    }
    .hero-section::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at center, rgba(102,126,234,0.05) 0%, transparent 60%);
        pointer-events: none;
    }
    .hero-title {
        font-size: 3.5rem;
        font-weight: 900;
        background: linear-gradient(135deg, #667eea, #a78bfa, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 1rem;
        letter-spacing: -1px;
    }
    .hero-subtitle {
        font-size: 1.25rem;
        color: #cccccc;
        margin-bottom: 0.5rem;
        line-height: 1.7;
    }
    .hero-tagline {
        font-size: 1rem;
        color: #888888;
        margin-bottom: 2.5rem;
    }
    .ticker-wrapper {
        background: rgba(102,126,234,0.08);
        border: 1px solid rgba(102,126,234,0.3);
        border-radius: 10px;
        padding: 0.6rem 1rem;
        margin: 1.5rem 0 2rem 0;
        overflow: hidden;
        white-space: nowrap;
    }
    .ticker-label {
        display: inline-block;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 0.2rem 0.6rem;
        border-radius: 5px;
        margin-right: 1rem;
        letter-spacing: 1px;
    }
    .ticker-text {
        display: inline-block;
        color: #cccccc;
        font-size: 0.9rem;
        animation: ticker 30s linear infinite;
    }
    @keyframes ticker {
        0%   { transform: translateX(100%); }
        100% { transform: translateX(-100%); }
    }
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 1.2rem;
        margin: 2rem 0;
    }
    .feature-card {
        background: rgba(15,15,26,0.85);
        border: 1px solid #2a2a3e;
        border-radius: 18px;
        padding: 1.8rem 1.4rem;
        text-align: center;
        transition: all 0.35s ease;
        cursor: pointer;
    }
    .feature-card:hover {
        border-color: #667eea;
        transform: translateY(-6px);
        box-shadow: 0 12px 35px rgba(102,126,234,0.25);
        background: rgba(102,126,234,0.08);
    }
    .feature-icon { font-size: 2.8rem; margin-bottom: 0.8rem; }
    .feature-title { color: #ffffff; font-size: 1.05rem; font-weight: 700; margin-bottom: 0.4rem; }
    .feature-desc { color: #aaaaaa; font-size: 0.88rem; line-height: 1.5; }
    .stats-row { display: flex; justify-content: center; gap: 3rem; margin: 2.5rem 0 1rem 0; }
    .stat-item { text-align: center; }
    .stat-num {
        font-size: 2.2rem;
        font-weight: 900;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .stat-lbl { color: #888888; font-size: 0.85rem; margin-top: 0.2rem; }
    .newspaper-strip {
        display: flex;
        gap: 1rem;
        margin: 2rem 0;
        overflow: hidden;
    }
    .np-card {
        flex: 1;
        background: linear-gradient(135deg, #1a1a2e, #0f0f1a);
        border: 1px solid #2a2a3e;
        border-radius: 14px;
        padding: 1.2rem;
        min-width: 0;
        transition: border-color 0.3s;
    }
    .np-card:hover { border-color: #667eea; }
    .np-card-cat { font-size: 0.7rem; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase; margin-bottom: 0.5rem; }
    .np-card-headline { color: #ffffff; font-size: 0.92rem; font-weight: 600; line-height: 1.4; margin-bottom: 0.4rem; }
    .np-card-meta { color: #666; font-size: 0.75rem; }
    .steps-row {
        display: flex;
        gap: 1rem;
        margin: 1.5rem 0;
        flex-wrap: wrap;
    }
    .step-box {
        flex: 1;
        background: rgba(15,15,26,0.8);
        border: 1px solid #2a2a3e;
        border-radius: 14px;
        padding: 1.2rem;
        position: relative;
    }
    .step-num {
        display: inline-block;
        width: 32px;
        height: 32px;
        line-height: 32px;
        text-align: center;
        border-radius: 50%;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        font-weight: 800;
        font-size: 0.9rem;
        margin-bottom: 0.6rem;
    }
    .step-title { color: #ffffff; font-weight: 700; font-size: 0.95rem; margin-bottom: 0.2rem; }
    .step-desc { color: #aaaaaa; font-size: 0.8rem; line-height: 1.4; }
    .main-header {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.5);
        border: 1px solid #667eea;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .main-header-left { text-align: left; }
    .main-header h1 { font-size: 2rem; margin-bottom: 0.2rem; background: linear-gradient(135deg, #667eea, #764ba2); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; }
    .main-header p { font-size: 0.95rem; opacity: 0.8; color: #cccccc; }
    .section-header {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 100%);
        color: #ffffff;
        padding: 0.8rem 1.5rem;
        border-radius: 12px;
        margin: 1rem 0 1.5rem 0;
        font-weight: 600;
        font-size: 1.2rem;
        border: 1px solid #667eea;
    }
    .card {
        background: rgba(15,15,26,0.8);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        border: 1px solid #2a2a3e;
        transition: all 0.3s ease;
    }
    .card:hover { transform: translateY(-5px); border-color: #667eea; box-shadow: 0 5px 20px rgba(102,126,234,0.2); }
    .card h4 { color: #ffffff; margin-bottom: 0.5rem; font-size: 1.1rem; }
    .card p { color: #cccccc; line-height: 1.5; }
    .readability-badge {
        display: inline-block; padding: 0.4rem 1rem; border-radius: 20px;
        font-size: 0.85rem; font-weight: 700; margin: 0.3rem 0;
    }
    .readability-easy { background: linear-gradient(135deg, #4CAF50, #2E7D32); color: white; }
    .readability-medium { background: linear-gradient(135deg, #FF9800, #E65100); color: white; }
    .readability-hard { background: linear-gradient(135deg, #f44336, #c62828); color: white; }
    .stat-row {
        display: flex; justify-content: space-between; align-items: center;
        padding: 0.4rem 0; border-bottom: 1px solid #2a2a3e;
        color: #cccccc; font-size: 0.9rem;
    }
    .stat-row span.val { color: #667eea; font-weight: 600; }
    .footer {
        text-align: center; padding: 2rem; margin-top: 2rem;
        border-top: 1px solid #2a2a3e; color: #888888;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white; border: none; border-radius: 10px;
        padding: 0.5rem 2rem; font-weight: 600; transition: all 0.3s;
    }
    .stButton > button:hover { transform: scale(1.05); box-shadow: 0 5px 20px rgba(102,126,234,0.4); }
    .stTextArea textarea {
        background: rgba(15,15,26,0.8); border: 1px solid #2a2a3e;
        border-radius: 10px; color: #ffffff; font-size: 14px;
    }
    .stTextArea label { color: #ffffff !important; }
    .stTextInput input {
        background: rgba(15,15,26,0.8); border: 1px solid #2a2a3e;
        border-radius: 10px; color: #ffffff;
    }
    .stTextInput label { color: #ffffff !important; }
    .stSelectbox label { color: #ffffff !important; }
    .stRadio label { color: #ffffff !important; }
    .stMarkdown p { color: #e0e0e0; }
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 { color: #ffffff; }
    .stDownloadButton button { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }
    .stProgress > div > div { background-color: #667eea; }
    [data-testid="stMetricValue"] { color: #667eea; font-size: 1.8rem; }
    [data-testid="stMetricLabel"] { color: #ffffff; }
    .auth-card {
        background: rgba(15,15,26,0.9);
        backdrop-filter: blur(12px);
        border-radius: 24px;
        padding: 1.8rem;
        border: 1px solid #667eea;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        margin-bottom: 1.5rem;
    }
    .avatar-circle {
        width: 40px;
        height: 40px;
        background: linear-gradient(135deg, #667eea, #764ba2);
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: bold;
        font-size: 18px;
    }
    .history-entry {
        background: rgba(15,15,26,0.7);
        border-radius: 12px;
        padding: 0.8rem;
        margin-bottom: 0.8rem;
        border-left: 3px solid #667eea;
    }
    .history-time { font-size: 0.7rem; color: #aaa; margin-bottom: 0.3rem; }
    .history-question { font-weight: 600; color: #a78bfa; margin-top: 0.3rem; }
    .history-answer { font-size: 0.85rem; color: #dddddd; }
    
    /* Right column footer text */
    .right-footer {
        margin-top: 1.5rem;
        padding-top: 1rem;
        border-top: 1px solid #3a2a5a;
        font-size: 0.8rem;
        color: #888888;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------- Helper Functions -------------------------
def count_syllables(word):
    word = word.lower().strip(".,!?;:")
    if len(word) <= 3:
        return 1
    vowels = "aeiouy"
    count, prev_vowel = 0, False
    for ch in word:
        is_v = ch in vowels
        if is_v and not prev_vowel:
            count += 1
        prev_vowel = is_v
    if word.endswith("e"):
        count -= 1
    return max(1, count)

def compute_text_stats(text):
    if not text or not text.strip():
        return None
    try:
        sentences = sent_tokenize(text)
    except Exception:
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    words = re.findall(r'\b[a-zA-Z]+\b', text)
    num_sentences = max(len(sentences), 1)
    num_words = max(len(words), 1)
    num_chars = len(text)
    syllable_counts = [count_syllables(w) for w in words]
    total_syllables = sum(syllable_counts)
    complex_words = sum(1 for s in syllable_counts if s >= 3)
    avg_word_len = sum(len(w) for w in words) / num_words
    avg_sentence_len = num_words / num_sentences
    avg_syl = total_syllables / num_words
    flesch = max(0, min(100, 206.835 - 1.015 * avg_sentence_len - 84.6 * avg_syl))
    fk_grade = max(0, 0.39 * avg_sentence_len + 11.8 * avg_syl - 15.59)
    fog = 0.4 * (avg_sentence_len + 100 * complex_words / num_words)
    unique_words = len(set(w.lower() for w in words))
    vocab_richness = unique_words / num_words * 100
    reading_time_sec = (num_words / 200) * 60
    if flesch >= 70:   ease_label, ease_class = "Easy", "easy"
    elif flesch >= 50: ease_label, ease_class = "Moderate", "medium"
    else:              ease_label, ease_class = "Difficult", "hard"
    return dict(num_chars=num_chars, num_words=num_words, num_sentences=num_sentences,
                unique_words=unique_words, vocab_richness=round(vocab_richness,1),
                avg_word_len=round(avg_word_len,2), avg_sentence_len=round(avg_sentence_len,1),
                avg_syl=round(avg_syl,2), complex_words=complex_words,
                flesch=round(flesch,1), fk_grade=round(fk_grade,1), fog=round(fog,1),
                reading_time_sec=reading_time_sec, ease_label=ease_label, ease_class=ease_class)

def fmt_reading_time(s):
    return f"{int(s)}s" if s < 60 else f"{int(s//60)}m {int(s%60)}s"

STOP_WORDS = set(stopwords.words('english'))
def preprocess(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = [t for t in text.split() if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)

@st.cache_resource
def load_classifier():
    model_name = "wasana-k1015/news-classifier"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    return pipeline("text-classification", model=model, tokenizer=tokenizer, truncation=True, max_length=512)

@st.cache_resource
def load_qa():
    from transformers import AutoModelForQuestionAnswering
    model_name = "distilbert-base-cased-distilled-squad"
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer

def get_answer(question, context, model, tokenizer):
    inputs = tokenizer(question, context, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    start = torch.argmax(outputs.start_logits)
    end   = torch.argmax(outputs.end_logits) + 1
    answer = tokenizer.decode(inputs['input_ids'][0][start:end])
    return answer if answer.strip() else "No answer found"

LABEL_MAP = {
    "LABEL_0": "Business", "LABEL_1": "Opinion",
    "LABEL_2": "Political gossip", "LABEL_3": "Sports", "LABEL_4": "World news",
}
COLOR_MAP = {
    "Business": "#4CAF50", "Opinion": "#FF9800",
    "Political gossip": "#f44336", "Sports": "#2196F3", "World news": "#9C27B0"
}

# ------------------------- PAGE: HOME -------------------------
def show_home():
    left_col, right_col = st.columns([2, 1])

    with left_col:
        st.markdown("""
        <div class="hero-section">
            <div style="font-size:4rem; margin-bottom:0.5rem;">📰</div>
            <div class="hero-title app-name-bold">Daily Mirror News Analyser</div>
            <div class="hero-subtitle">
                AI-powered text analytics for Sri Lanka's leading English daily.<br>
                Classify articles, ask questions, and explore language at a glance.
            </div>
            <div class="hero-tagline">Powered by DistilBERT · Hugging Face Transformers · Streamlit</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="ticker-wrapper">
            <span class="ticker-label">LIVE</span>
            <span class="ticker-text">
                📈 Business &nbsp;·&nbsp; 💭 Opinion &nbsp;·&nbsp; 🗳️ Political Gossip &nbsp;·&nbsp;
                ⚽ Sports &nbsp;·&nbsp; 🌍 World News &nbsp;·&nbsp;
                Upload your CSV · Get instant classifications · Ask questions about any article ·
                Generate word clouds · Analyse readability &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
            </span>
        </div>
        """, unsafe_allow_html=True)

        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        col_s1.metric("News Categories", "5")
        col_s2.metric("Model Accuracy", "87%")
        col_s3.metric("Max Token Length", "512")
        col_s4.metric("App Components", "3")

        st.markdown("#### 🗞️ Sample News — What the Analyser Handles")
        st.markdown("""
        <div class="newspaper-strip">
            <div class="np-card"><div class="np-card-cat" style="color:#4CAF50;">💰 Business</div><div class="np-card-headline">Central Bank holds policy rate steady amid inflation concerns</div><div class="np-card-meta">Daily Mirror · Economics Desk</div></div>
            <div class="np-card"><div class="np-card-cat" style="color:#2196F3;">⚽ Sports</div><div class="np-card-headline">Sri Lanka clinch thrilling last-over win in T20 series opener</div><div class="np-card-meta">Daily Mirror · Sports Desk</div></div>
            <div class="np-card"><div class="np-card-cat" style="color:#f44336;">🗳️ Political Gossip</div><div class="np-card-headline">Cabinet reshuffle sparks speculation ahead of local polls</div><div class="np-card-meta">Daily Mirror · Political Correspondent</div></div>
            <div class="np-card"><div class="np-card-cat" style="color:#9C27B0;">🌍 World News</div><div class="np-card-headline">UN summit calls for renewed climate action from developing nations</div><div class="np-card-meta">Daily Mirror · World Desk</div></div>
            <div class="np-card"><div class="np-card-cat" style="color:#FF9800;">💭 Opinion</div><div class="np-card-headline">Why Sri Lanka must invest in renewable energy now, not later</div><div class="np-card-meta">Daily Mirror · Editorial</div></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### ✨ What You Can Do")
        st.markdown("""
        <div class="feature-grid">
            <div class="feature-card"><div class="feature-icon">📂</div><div class="feature-title">Batch Classification</div><div class="feature-desc">Upload CSV, classify every record into 5 categories instantly.</div></div>
            <div class="feature-card"><div class="feature-icon">🤖</div><div class="feature-title">Q&A Pipeline</div><div class="feature-desc">Ask who, what, when, where — get precise answers from any article.</div></div>
            <div class="feature-card"><div class="feature-icon">☁️</div><div class="feature-title">Word Cloud Explorer</div><div class="feature-desc">Visualise the most frequent words in your dataset.</div></div>
            <div class="feature-card"><div class="feature-icon">📐</div><div class="feature-title">Readability Analyser</div><div class="feature-desc">Flesch, Fog Index, grade level, vocabulary richness.</div></div>
            <div class="feature-card"><div class="feature-icon">📊</div><div class="feature-title">Category Analytics</div><div class="feature-desc">Interactive pie charts after classification.</div></div>
            <div class="feature-card"><div class="feature-icon">💾</div><div class="feature-title">Downloadable Results</div><div class="feature-desc">Export classified data as output.csv.</div></div>
        </div>
        """, unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="auth-card">', unsafe_allow_html=True)
        st.markdown("### 🔐 Access the Analyser")
        tab1, tab2 = st.tabs(["Login", "Register"])
        with tab1:
            login_email = st.text_input("Email", key="home_login_email")
            login_password = st.text_input("Password", type="password", key="home_login_password")
            if st.button("Login", key="home_login_btn", use_container_width=True):
                if authenticate_user(login_email, login_password):
                    users = load_users()
                    st.session_state.logged_in = True
                    st.session_state.current_user = login_email
                    st.session_state.user_display_name = users[login_email]['display_name']
                    st.success(f"Welcome back, {st.session_state.user_display_name}!")
                    st.session_state['page'] = 'app'
                    st.rerun()
                else:
                    st.error("Invalid email or password")
        with tab2:
            reg_email = st.text_input("Email", key="home_reg_email")
            reg_name = st.text_input("Display Name", key="home_reg_name")
            reg_pass = st.text_input("Password", type="password", key="home_reg_pass")
            reg_confirm = st.text_input("Confirm Password", type="password", key="home_reg_confirm")
            if st.button("Register", key="home_reg_btn", use_container_width=True):
                if reg_pass != reg_confirm:
                    st.error("Passwords do not match")
                elif register_user(reg_email, reg_pass, reg_name):
                    st.success("Registration successful! Please login.")
                else:
                    st.error("Email already exists")
        st.markdown('</div>', unsafe_allow_html=True)

        # How it Works (steps)
        st.markdown("#### 🔧 How It Works")
        st.markdown("""
        <div class="steps-row">
            <div class="step-box">
                <div class="step-num">1</div>
                <div class="step-title">Upload Your Data</div>
                <div class="step-desc">CSV with a <code>content</code> column.</div>
            </div>
            <div class="step-box">
                <div class="step-num">2</div>
                <div class="step-title">AI Preprocessing</div>
                <div class="step-desc">Cleaned & stopwords removed.</div>
            </div>
            <div class="step-box">
                <div class="step-num">3</div>
                <div class="step-title">DistilBERT Classification</div>
                <div class="step-desc">87% accuracy on 5 categories.</div>
            </div>
            <div class="step-box">
                <div class="step-num">4</div>
                <div class="step-title">Explore & Download</div>
                <div class="step-desc">Charts, word clouds, Q&A, export.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.info("💡 After logging in, you'll be taken to the full-featured dashboard with classification, Q&A, word clouds, and readability tools.")

        # Footer text moved here
        st.markdown("""
        <div class="right-footer">
            📰 Data sourced from <strong>Daily Mirror Online</strong> — Sri Lanka's leading English daily<br>
            Built with ❤️ using Streamlit · Hugging Face Transformers · PyTorch · Plotly<br>
            In23-S5-DA3111 Text Analytics · Group Assignment
        </div>
        """, unsafe_allow_html=True)

# ------------------------- PAGE: MAIN APP -------------------------
def show_app():
    with st.sidebar:
        st.markdown("## 📊 Dashboard")
        col_av, col_nm = st.columns([1, 3])
        with col_av:
            st.markdown(f"""
            <div class="avatar-circle">
                {st.session_state.user_display_name[0].upper()}
            </div>
            """, unsafe_allow_html=True)
        with col_nm:
            st.markdown(f"*{st.session_state.user_display_name}*")
            st.caption(st.session_state.current_user)
        st.markdown("---")
        st.markdown("### 📜 Recent Activity")
        history = get_user_history(st.session_state.current_user)
        if history:
            for entry in reversed(history[-5:]):
                if entry['type'] == 'classification':
                    st.markdown(f"""
                    <div class="history-entry">
                        <div class="history-time">📁 {entry['timestamp'][:16]}</div>
                        <div>Classified <strong>{entry['file']}</strong> ({entry['num']} articles)</div>
                    </div>
                    """, unsafe_allow_html=True)
                elif entry['type'] == 'qa':
                    st.markdown(f"""
                    <div class="history-entry">
                        <div class="history-time">❓ {entry['timestamp'][:16]}</div>
                        <div><strong>Article preview:</strong> {entry.get('context_preview', '')}</div>
                        <div class="history-question">Q: {entry.get('question', '')}</div>
                        <div class="history-answer">A: {entry.get('answer', '')}</div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("No activity yet")
        st.markdown("---")
        if st.button("🏠 Back to Home", use_container_width=True):
            st.session_state['page'] = 'home'
            st.rerun()
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.current_user = None
            st.session_state.user_display_name = None
            st.session_state['page'] = 'home'
            st.rerun()
        st.markdown("---")
        st.markdown("### 📌 About")
        st.info("""
        *Daily Mirror News Analyser* helps you:
        - 🏷️ Classify news into 5 categories
        - ❓ Answer questions about news
        - ☁️ Generate word clouds
        - 📐 Analyse text readability
        """)
        st.markdown("### 🏷️ Categories")
        for cat, desc in {
            "Business": "💰 Financial & economic news",
            "Opinion": "💭 Editorials & viewpoints",
            "Political gossip": "🗳️ Political discussions",
            "Sports": "⚽ Sports events & updates",
            "World news": "🌍 International affairs"
        }.items():
            st.markdown(f"*{cat}* — {desc}")
        st.markdown("---")
        st.markdown("### ⚡ Model Info")
        st.markdown("- Model: DistilBERT\n- Categories: 5\n- Accuracy: 87%\n- Max length: 512 tokens")
        st.markdown("---")
        st.markdown("### 📐 Readability Analyser")
        sidebar_text = st.text_area("Paste article text:", height=130,
                                    placeholder="Paste a news article here…",
                                    key="sidebar_readability_input",
                                    label_visibility="collapsed")
        if st.button("📐 Analyse Text", use_container_width=True, key="sidebar_analyse_btn"):
            if not sidebar_text.strip():
                st.warning("⚠️ Please paste some text first.")
            else:
                stats = compute_text_stats(sidebar_text)
                if stats:
                    st.markdown(f'<div class="readability-badge readability-{stats["ease_class"]}">{stats["ease_label"]} Read · Flesch {stats["flesch"]}</div>', unsafe_allow_html=True)
                    g1, g2 = st.columns(2)
                    g1.metric("🎓 FK Grade", stats["fk_grade"])
                    g2.metric("🌫️ Fog Index", stats["fog"])
                    rows = [
                        ("Characters", f"{stats['num_chars']:,}"),
                        ("Words", f"{stats['num_words']:,}"),
                        ("Sentences", f"{stats['num_sentences']:,}"),
                        ("Unique words", f"{stats['unique_words']:,}"),
                        ("Vocab richness", f"{stats['vocab_richness']}%"),
                        ("Avg word length", f"{stats['avg_word_len']} chars"),
                        ("Avg sentence len", f"{stats['avg_sentence_len']} words"),
                        ("Est. reading time", fmt_reading_time(stats['reading_time_sec'])),
                    ]
                    html = "".join(f'<div class="stat-row"><span>{l}</span><span class="val">{v}</span></div>' for l,v in rows)
                    st.markdown(f'<div style="margin-top:0.5rem">{html}</div>', unsafe_allow_html=True)

    # Main app header
    st.markdown("""
    <div class="main-header">
        <div class="main-header-left">
            <h1 class="app-name-italic">📰 Daily Mirror News Analyser</h1>
            <p>News Classification · Question Answering · Text Exploration</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1], gap="large")

    # Component 1: Classification
    with col1:
        st.markdown('<div class="section-header">📂 News Classification</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="card">
            <h4>📤 Upload CSV File</h4>
            <p>Upload a CSV with a <code>content</code> column containing news articles.</p>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader("Choose CSV file", type=["csv"], label_visibility="collapsed")

        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            if 'content' not in df.columns:
                st.error("❌ CSV must contain a 'content' column.")
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric("📄 Records", len(df))
                c2.metric("📊 Columns", len(df.columns))
                c3.metric("📏 Avg Length", f"{df['content'].astype(str).str.len().mean():.0f} chars")
                st.dataframe(df[['content']].head(3), use_container_width=True)

                if st.button("🚀 Start Classification", use_container_width=True):
                    with st.spinner("🔮 Analysing articles…"):
                        classifier = load_classifier()
                        df['clean_content'] = df['content'].apply(preprocess)
                        labels = []
                        bar = st.progress(0)
                        status = st.empty()
                        for i, text in enumerate(df['clean_content']):
                            status.text(f"Processing {i+1} of {len(df)}…")
                            if text.strip():
                                res = classifier(text[:512])
                                labels.append(LABEL_MAP.get(res[0]['label'], res[0]['label']))
                            else:
                                labels.append("Unknown")
                            bar.progress((i+1)/len(df))
                        status.text("✅ Done!")
                        df['predicted_category'] = labels
                        df_out = df.drop(columns=['clean_content'], errors='ignore')
                        st.success("✅ Classification Complete!")

                        save_user_history(st.session_state.current_user, {
                            'type': 'classification',
                            'file': uploaded_file.name,
                            'num': len(df_out)
                        })

                        counts = df_out['predicted_category'].value_counts()
                        fig = px.pie(values=counts.values, names=counts.index,
                                     title="Category Distribution", color=counts.index,
                                     color_discrete_map=COLOR_MAP, hole=0.4)
                        fig.update_layout(height=380, paper_bgcolor='rgba(0,0,0,0)',
                                          plot_bgcolor='rgba(0,0,0,0)', font=dict(color='white'))
                        st.plotly_chart(fig, use_container_width=True)

                        st.dataframe(df_out[['content','predicted_category']].head(10), use_container_width=True)
                        st.download_button("💾 Download output.csv",
                                           df_out.to_csv(index=False).encode('utf-8'),
                                           "output.csv", "text/csv", use_container_width=True)
                        st.session_state['classified_df'] = df_out

    # Component 2: Q&A
    with col2:
        st.markdown('<div class="section-header">🤖 Question Answering</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="card">
            <h4>❓ Ask Questions About News</h4>
            <p>Paste any article and ask questions to extract key information.</p>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("💡 Example Questions"):
            st.markdown("- *Who* is mentioned?\n- *What* happened?\n- *When* did it occur?\n- *Where* did it take place?")

        context = st.text_area("📝 News Article Content", height=200,
                                placeholder="Paste the full news article here…")
        question = st.text_input("❓ Your Question", placeholder="e.g. Who won the match?")

        if st.button("🔍 Get Answer", use_container_width=True):
            if not context.strip():
                st.warning("⚠️ Please paste some news content first.")
            elif not question.strip():
                st.warning("⚠️ Please enter a question.")
            else:
                with st.spinner("🤔 Finding answer…"):
                    try:
                        qa_model, qa_tok = load_qa()
                        answer = get_answer(question, context, qa_model, qa_tok)
                        context_preview = context[:150] + "..." if len(context) > 150 else context
                        save_user_history(st.session_state.current_user, {
                            'type': 'qa',
                            'context_preview': context_preview,
                            'question': question,
                            'answer': answer[:200] + "..." if len(answer) > 200 else answer
                        })
                        st.markdown(f"""
                        <div style="background:rgba(30,30,46,0.6);border-radius:15px;padding:1.5rem;
                                    margin-top:1rem;border:1px solid #667eea;">
                            <h4 style="color:#667eea;margin-bottom:0.5rem;">📌 Answer</h4>
                            <p style="font-size:1.1rem;line-height:1.5;">{answer}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"Error: {e}")

    # Component 3: Word Cloud
    st.markdown("---")
    st.markdown('<div class="section-header">☁️ Word Cloud Explorer</div>', unsafe_allow_html=True)

    wc_col1, wc_col2 = st.columns([1, 2])
    with wc_col1:
        st.markdown('<div class="card"><h4>🎨 Generate Word Cloud</h4><p>Visualise the most frequent words in your articles.</p></div>', unsafe_allow_html=True)
        wc_source = st.radio("Text source:", ["📊 Classified Data", "✏️ Custom Text"])
        if wc_source == "📊 Classified Data":
            if 'classified_df' in st.session_state:
                df_wc = st.session_state['classified_df']
                cats = ["All"] + sorted(df_wc['predicted_category'].unique().tolist())
                sel = st.selectbox("Filter by category:", cats)
                if sel != "All":
                    df_wc = df_wc[df_wc['predicted_category'] == sel]
                wc_text = " ".join(df_wc['content'].dropna().astype(str).tolist())
                st.info(f"📊 Using {len(df_wc)} articles")
            else:
                wc_text = ""
                st.warning("⚠️ Classify a CSV first.")
        else:
            custom_text = st.text_area("Enter text:", height=150)
            wc_text = custom_text
        gen_btn = st.button("✨ Generate Word Cloud", use_container_width=True)

    with wc_col2:
        if gen_btn:
            if not wc_text.strip():
                st.warning("⚠️ No text available.")
            else:
                with st.spinner("🎨 Creating…"):
                    clean = preprocess(wc_text)
                    if clean.strip():
                        wc = WordCloud(width=800, height=420, background_color='#1e1e2e',
                                       colormap='viridis', max_words=150).generate(clean)
                        fig, ax = plt.subplots(figsize=(12, 6))
                        fig.patch.set_facecolor('#1e1e2e')
                        ax.imshow(wc, interpolation='bilinear')
                        ax.axis('off')
                        st.pyplot(fig)
                        top10 = Counter(clean.split()).most_common(10)
                        st.markdown("#### 📊 Top 10 Words")
                        for w, c in top10:
                            st.markdown(f"- *{w}* : {c} occurrences")

    st.markdown("""
    <div class="footer">
        <p>Built with ❤️ using Streamlit · Hugging Face Transformers · PyTorch</p>
        <p>Daily Mirror News Analyser · Text Analytics Project</p>
    </div>
    """, unsafe_allow_html=True)

# ------------------------- ROUTER -------------------------
if st.session_state['page'] == 'home':
    show_home()
else:
    if not st.session_state.logged_in:
        st.session_state['page'] = 'home'
        st.rerun()
    else:
        show_app()

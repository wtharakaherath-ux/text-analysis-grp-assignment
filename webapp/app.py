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
import time

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
from nltk.corpus import stopwords

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Daily Mirror News Analyser | News Classification",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS for Dark Theme with Better Text Visibility ────────────────────
st.markdown("""
<style>
    /* Dark background for main app */
    .stApp {
        background: linear-gradient(135deg, #0a0a0a 0%, #1a1a2e 100%);
    }
    
    /* Main header styling */
    .main-header {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 100%);
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.5);
        border: 1px solid #667eea;
    }
    .main-header h1 {
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .main-header p {
        font-size: 1.1rem;
        opacity: 0.9;
        color: #ffffff;
    }
    
    /* Section headers */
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
    
    /* Card styling - Dark transparent */
    .card {
        background: rgba(15, 15, 26, 0.8);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        border: 1px solid #2a2a3e;
        transition: all 0.3s ease;
    }
    .card:hover {
        transform: translateY(-5px);
        border-color: #667eea;
        box-shadow: 0 5px 20px rgba(102,126,234,0.2);
    }
    .card h4 {
        color: #ffffff;
        margin-bottom: 0.5rem;
        font-size: 1.1rem;
    }
    .card p {
        color: #cccccc;
        line-height: 1.5;
    }
    
    /* Stats cards */
    .stat-card {
        background: rgba(15, 15, 26, 0.8);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #2a2a3e;
        transition: all 0.3s ease;
    }
    .stat-card:hover {
        border-color: #667eea;
        transform: translateY(-3px);
    }
    .stat-number {
        font-size: 2rem;
        font-weight: bold;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .stat-label {
        font-size: 0.9rem;
        color: #aaaaaa;
    }
    
    /* Badge styling */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 0.2rem;
    }
    .badge-business { background: linear-gradient(135deg, #4CAF50, #2E7D32); color: white; }
    .badge-opinion { background: linear-gradient(135deg, #FF9800, #E65100); color: white; }
    .badge-political { background: linear-gradient(135deg, #f44336, #c62828); color: white; }
    .badge-sports { background: linear-gradient(135deg, #2196F3, #0D47A1); color: white; }
    .badge-world { background: linear-gradient(135deg, #9C27B0, #6A1B9A); color: white; }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        margin-top: 2rem;
        border-top: 1px solid #2a2a3e;
        color: #888888;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s;
    }
    .stButton > button:hover {
        transform: scale(1.05);
        box-shadow: 0 5px 20px rgba(102,126,234,0.4);
    }
    
    /* File uploader styling */
    .stFileUploader {
        background: rgba(15, 15, 26, 0.6);
        border-radius: 10px;
        border: 1px dashed #667eea;
    }
    .stFileUploader label {
        color: #ffffff !important;
    }
    
    /* Text area styling */
    .stTextArea textarea {
        background: rgba(15, 15, 26, 0.8);
        border: 1px solid #2a2a3e;
        border-radius: 10px;
        color: #ffffff;
        font-size: 14px;
    }
    .stTextArea textarea:focus {
        border-color: #667eea;
    }
    .stTextArea label {
        color: #ffffff !important;
    }
    
    /* Text input styling */
    .stTextInput input {
        background: rgba(15, 15, 26, 0.8);
        border: 1px solid #2a2a3e;
        border-radius: 10px;
        color: #ffffff;
    }
    .stTextInput input:focus {
        border-color: #667eea;
    }
    .stTextInput label {
        color: #ffffff !important;
    }
    
    /* Info box styling */
    .stInfo {
        background: rgba(15, 15, 26, 0.8);
        border: 1px solid #667eea;
        border-radius: 10px;
        color: #ffffff;
    }
    .stInfo p {
        color: #ffffff;
    }
    
    /* Success box styling */
    .stSuccess {
        background: rgba(76, 175, 80, 0.15);
        border: 1px solid #4CAF50;
        border-radius: 10px;
        color: #4CAF50;
    }
    .stSuccess p {
        color: #4CAF50;
    }
    
    /* Warning box styling */
    .stWarning {
        background: rgba(255, 152, 0, 0.15);
        border: 1px solid #FF9800;
        border-radius: 10px;
        color: #FF9800;
    }
    .stWarning p {
        color: #FF9800;
    }
    
    /* Error box styling */
    .stError {
        background: rgba(244, 67, 54, 0.15);
        border: 1px solid #f44336;
        border-radius: 10px;
        color: #f44336;
    }
    .stError p {
        color: #f44336;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: rgba(15, 15, 26, 0.8);
        border: 1px solid #2a2a3e;
        border-radius: 10px;
        color: #ffffff;
    }
    .streamlit-expanderHeader:hover {
        border-color: #667eea;
    }
    
    /* Dataframe styling */
    .dataframe {
        background: rgba(15, 15, 26, 0.8);
        color: #ffffff;
    }
    .dataframe th {
        background: #1a1a2e;
        color: #667eea;
    }
    .dataframe td {
        color: #ffffff;
    }
    
    /* Metric styling */
    [data-testid="stMetricValue"] {
        color: #667eea;
        font-size: 1.8rem;
    }
    [data-testid="stMetricLabel"] {
        color: #ffffff;
    }
    
    /* Sidebar styling */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a0a0a 0%, #0f0f1a 100%);
        border-right: 1px solid #2a2a3e;
    }
    
    /* Sidebar text */
    .sidebar-content {
        color: #ffffff;
    }
    [data-testid="stSidebar"] .stMarkdown {
        color: #ffffff;
    }
    [data-testid="stSidebar"] p {
        color: #cccccc;
    }
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3 {
        color: #ffffff;
    }
    
    /* Selectbox styling */
    .stSelectbox select {
        background: rgba(15, 15, 26, 0.8);
        border: 1px solid #2a2a3e;
        border-radius: 10px;
        color: #ffffff;
    }
    .stSelectbox label {
        color: #ffffff !important;
    }
    
    /* Radio button styling */
    .stRadio label {
        color: #ffffff !important;
    }
    
    /* Markdown text in main area */
    .stMarkdown p {
        color: #e0e0e0;
    }
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
        color: #ffffff;
    }
    
    /* Download button text */
    .stDownloadButton button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    /* Progress bar styling */
    .stProgress > div > div {
        background-color: #667eea;
    }
    
    /* Spinner text */
    .stSpinner > div {
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar with info ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Dashboard")
    st.markdown("---")
    
    st.markdown("### 📌 About")
    st.info("""
    **Daily Mirror News Analyser** helps you to:
    - 🏷️ Classify news into 5 categories
    - ❓ Answer questions about news content
    - ☁️ Generate insightful word clouds
    """)
    
    st.markdown("---")
    st.markdown("### 🏷️ Categories")
    
    categories_info = {
        "Business": "💰 Financial & economic news",
        "Opinion": "💭 Editorials & viewpoints",
        "Political gossip": "🗳️ Political discussions",
        "Sports": "⚽ Sports events & updates",
        "World news": "🌍 International affairs"
    }
    
    for cat, desc in categories_info.items():
        st.markdown(f"**{cat}** - *{desc}*")
    
    st.markdown("---")
    st.markdown("### 🚀 Features")
    st.markdown("""
    - ✅ Batch CSV classification
    - ✅ Real-time Q&A
    - ✅ Interactive word clouds
    - ✅ Download results
    - ✅ Category analytics
    """)

# ── Main Header (REMOVED AI-Powered text) ─────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📰 Daily Mirror News Analyser</h1>
    <p>News Classification & Question Answering System</p>
</div>
""", unsafe_allow_html=True)

# ── Preprocessing function ────────────────────────────────────────────────────
STOP_WORDS = set(stopwords.words('english'))

def preprocess(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)

# ── Load classification model ─────────────────────────────────────────────────
@st.cache_resource
def load_classifier():
    with st.spinner("🔄 Loading model... (first time may take a minute)"):
        model_name = "wasana-k1015/news-classifier"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        return pipeline("text-classification", model=model, tokenizer=tokenizer, truncation=True, max_length=512)

# ── Load QA model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_qa():
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    model_name = "distilbert-base-cased-distilled-squad"
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer

def get_answer(question, context, model, tokenizer):
    inputs = tokenizer(question, context, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    answer_start = torch.argmax(outputs.start_logits)
    answer_end = torch.argmax(outputs.end_logits) + 1
    answer = tokenizer.decode(inputs['input_ids'][0][answer_start:answer_end])
    return answer if answer.strip() else "No answer found"

# ── Label mapping ────────────────────────────────────────────────────────────
LABEL_MAP = {
    "LABEL_0": "Business",
    "LABEL_1": "Opinion",
    "LABEL_2": "Political gossip",
    "LABEL_3": "Sports",
    "LABEL_4": "World news",
}

# Color mapping for categories
COLOR_MAP = {
    "Business": "#4CAF50",
    "Opinion": "#FF9800",
    "Political gossip": "#f44336",
    "Sports": "#2196F3",
    "World news": "#9C27B0"
}

# ── Layout: Two columns for main components ───────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")

# ═══════════════════════════════════════════════════════════════════════════════
# COMPONENT 1: Text Classification
# ═══════════════════════════════════════════════════════════════════════════════
with col1:
    st.markdown('<div class="section-header">📂 News Classification</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="card">
        <h4>📤 Upload CSV File</h4>
        <p>Upload a CSV file with a <code>content</code> column containing news articles.</p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"], label_visibility="collapsed")

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        
        if 'content' not in df.columns:
            st.error("❌ Error: CSV must contain a 'content' column")
        else:
            # Show file info
            col_info1, col_info2, col_info3 = st.columns(3)
            with col_info1:
                st.metric("📄 Total Records", len(df))
            with col_info2:
                st.metric("📊 Columns", len(df.columns))
            with col_info3:
                avg_length = df['content'].astype(str).str.len().mean()
                st.metric("📏 Avg Length", f"{avg_length:.0f} chars")
            
            st.markdown("#### 📋 Data Preview")
            st.dataframe(df[['content']].head(3), use_container_width=True)
            
            if st.button("🚀 Start Classification", use_container_width=True):
                with st.spinner("🔮 Analyzing news articles... This may take a moment"):
                    classifier = load_classifier()
                    df['clean_content'] = df['content'].apply(preprocess)
                    
                    labels = []
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for i, text in enumerate(df['clean_content']):
                        status_text.text(f"Processing article {i+1} of {len(df)}...")
                        if text.strip():
                            result = classifier(text[:512])
                            raw_label = result[0]['label']
                            labels.append(LABEL_MAP.get(raw_label, raw_label))
                        else:
                            labels.append("Unknown")
                        progress_bar.progress((i + 1) / len(df))
                    
                    status_text.text("✅ Classification complete!")
                    df['predicted_category'] = labels
                    df_out = df.drop(columns=['clean_content'], errors='ignore')
                    
                    # Show results with visualizations
                    st.success("✅ Classification Complete!")
                    
                    # Category distribution chart
                    st.markdown("#### 📊 Category Distribution")
                    category_counts = df_out['predicted_category'].value_counts()
                    
                    fig = px.pie(
                        values=category_counts.values,
                        names=category_counts.index,
                        title="News Category Distribution",
                        color=category_counts.index,
                        color_discrete_map=COLOR_MAP,
                        hole=0.4
                    )
                    fig.update_layout(
                        showlegend=True, 
                        height=400,
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='white')
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Results table
                    st.markdown("#### 📋 Classification Results")
                    st.dataframe(df_out[['content', 'predicted_category']].head(10), use_container_width=True)
                    
                    # Download button
                    csv_bytes = df_out.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="💾 Download Results (output.csv)",
                        data=csv_bytes,
                        file_name="output.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                    
                    # Store for word cloud
                    st.session_state['classified_df'] = df_out

# ═══════════════════════════════════════════════════════════════════════════════
# COMPONENT 2: Q&A Pipeline
# ═══════════════════════════════════════════════════════════════════════════════
with col2:
    st.markdown('<div class="section-header">🤖 Question Answering</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="card">
        <h4>❓ Ask Questions About News</h4>
        <p>Paste any news article and ask questions to extract key information.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Example suggestions
    with st.expander("💡 Example Questions"):
        st.markdown("""
        - **Who** is mentioned in the article?
        - **What** happened?
        - **When** did the event occur?
        - **Where** did it take place?
        - **Why** did this happen?
        """)
    
    context = st.text_area(
        "📝 News Article Content",
        height=200,
        placeholder="Paste the news article text here...",
        help="Paste the full news article you want to ask questions about"
    )
    
    question = st.text_input(
        "❓ Your Question",
        placeholder="e.g., Who won the match? What happened?",
        help="Ask a specific question about the news article"
    )
    
    if st.button("🔍 Get Answer", use_container_width=True):
        if not context.strip():
            st.warning("⚠️ Please paste some news content first.")
        elif not question.strip():
            st.warning("⚠️ Please enter a question.")
        else:
            with st.spinner("🤔 Reading the article and finding answer..."):
                try:
                    qa_model, qa_tokenizer = load_qa()
                    answer = get_answer(question, context, qa_model, qa_tokenizer)
                    
                    # Display answer in a nice card
                    st.markdown(f"""
                    <div style="background: rgba(30, 30, 46, 0.6); backdrop-filter: blur(10px); border-radius: 15px; padding: 1.5rem; margin-top: 1rem; border: 1px solid #667eea;">
                        <h4 style="color: #667eea; margin-bottom: 0.5rem;">📌 Answer</h4>
                        <p style="font-size: 1.1rem; line-height: 1.5;">{answer}</p>
                    </div>
                    """, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Error: {str(e)}")

# ═══════════════════════════════════════════════════════════════════════════════
# COMPONENT 3: Word Cloud Explorer
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown('<div class="section-header">☁️ Word Cloud Explorer</div>', unsafe_allow_html=True)

wc_col1, wc_col2 = st.columns([1, 2])

with wc_col1:
    st.markdown("""
    <div class="card">
        <h4>🎨 Generate Word Cloud</h4>
        <p>Visualize the most frequent words in your news articles.</p>
    </div>
    """, unsafe_allow_html=True)
    
    wc_source = st.radio(
        "Select text source:",
        ["📊 Classified Data", "✏️ Custom Text"],
        help="Choose where to get the text for word cloud"
    )
    
    if wc_source == "📊 Classified Data":
        if 'classified_df' in st.session_state:
            df_wc = st.session_state['classified_df']
            categories = ["All"] + sorted(df_wc['predicted_category'].unique().tolist())
            selected_category = st.selectbox("Filter by category:", categories)
            
            if selected_category != "All":
                df_wc = df_wc[df_wc['predicted_category'] == selected_category]
            
            wc_text = " ".join(df_wc['content'].dropna().astype(str).tolist())
            st.info(f"📊 Using {len(df_wc)} articles from {selected_category if selected_category != 'All' else 'all categories'}")
        else:
            wc_text = ""
            st.warning("⚠️ No classified data found. Please classify a CSV file first.")
    else:
        custom_text = st.text_area("Enter or paste your text:", height=150)
        wc_text = custom_text
        if wc_text:
            st.info(f"📝 Using {len(wc_text.split())} words")
    
    generate_button = st.button("✨ Generate Word Cloud", use_container_width=True)

with wc_col2:
    if generate_button:
        if not wc_text.strip():
            st.warning("⚠️ No text available to generate word cloud.")
        else:
            with st.spinner("🎨 Creating word cloud..."):
                clean = preprocess(wc_text)
                if clean.strip():
                    # Generate word cloud
                    wc = WordCloud(
                        width=800,
                        height=450,
                        background_color='#1e1e2e',
                        colormap='viridis',
                        max_words=150,
                        contour_width=1,
                        contour_color='#667eea'
                    ).generate(clean)
                    
                    # Create figure
                    fig, ax = plt.subplots(figsize=(12, 6))
                    fig.patch.set_facecolor('#1e1e2e')
                    ax.imshow(wc, interpolation='bilinear')
                    ax.axis('off')
                    
                    # Add title
                    ax.set_title("Word Cloud Visualization", color='#667eea', fontsize=14, pad=20)
                    
                    st.pyplot(fig)
                    
                    # Show top words
                    words = clean.split()
                    word_counts = Counter(words).most_common(10)
                    st.markdown("#### 📊 Top 10 Words")
                    for word, count in word_counts:
                        st.markdown(f"- **{word}** : {count} occurrences")
                else:
                    st.warning("⚠️ Not enough meaningful text to generate word cloud.")

# ═══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="footer">
    <p>Built with ❤️ using Streamlit, Hugging Face Transformers, and PyTorch</p>
    <p>Daily Mirror News Analyser | Text Analytics Project</p>
</div>
""", unsafe_allow_html=True)

# Show processing time in sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("### ⚡ Performance")
st.sidebar.markdown(f"- Model: DistilBERT")
st.sidebar.markdown(f"- Categories: 5")
st.sidebar.markdown(f"- Max length: 512 tokens")

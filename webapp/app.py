import streamlit as st
import pandas as pd
import torch
import re
import nltk
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from io import BytesIO

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
from nltk.corpus import stopwords

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Daily Mirror News Analyser",
    page_icon="📰",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1a1a2e, #16213e, #0f3460);
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
    }
    .section-header {
        background: #0f3460;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h1>📰 Daily Mirror News Analyser</h1>
    <p>Classify news articles & ask questions about the content</p>
</div>
""", unsafe_allow_html=True)

# ── Preprocessing (same as notebook) ─────────────────────────────────────────
STOP_WORDS = set(stopwords.words('english'))

def preprocess(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)      # remove URLs
    text = re.sub(r'[^a-z\s]', '', text)             # remove punctuation/numbers
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)

# ── Load classification model ─────────────────────────────────────────────────
@st.cache_resource
def load_classifier():
    model_name = "Nethmiii/results"   # <-- your fine-tuned model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    return pipeline("text-classification", model=model, tokenizer=tokenizer, truncation=True, max_length=512)

# ── Load QA model ─────────────────────────────────────────────────────────────
# Load QA model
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

# ── Label mapping (match your training labels) ────────────────────────────────
LABEL_MAP = {
    "LABEL_0": "Business",
    "LABEL_1": "Opinion",
    "LABEL_2": "Political_gossip",
    "LABEL_3": "Sports",
    "LABEL_4": "World_news",
}

# ═══════════════════════════════════════════════════════════════════════════════
# Layout: two columns
col1, col2 = st.columns([1, 1], gap="large")

# ── COMPONENT 1: Text Classification ─────────────────────────────────────────
with col1:
    st.markdown('<div class="section-header"><h3>📂 Component 1 – News Classifier</h3></div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Upload a CSV file (must have a 'content' column)", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        if 'content' not in df.columns:
            st.error("❌ The CSV must have a 'content' column.")
        else:
            st.success(f"✅ Loaded {len(df)} records.")
            st.dataframe(df.head(3))

            if st.button("🚀 Classify Articles"):
                with st.spinner("Loading model & classifying... (first run may take a minute)"):
                    classifier = load_classifier()
                    df['clean_content'] = df['content'].apply(preprocess)

                    labels = []
                    progress = st.progress(0)
                    for i, text in enumerate(df['clean_content']):
                        result = classifier(text[:512])
                        raw_label = result[0]['label']
                        labels.append(LABEL_MAP.get(raw_label, raw_label))
                        progress.progress((i + 1) / len(df))

                    df['class'] = labels
                    df_out = df.drop(columns=['clean_content'], errors='ignore')

                    st.success("✅ Classification complete!")
                    st.dataframe(df_out[['content', 'class']].head(10))

                    # Download button
                    csv_bytes = df_out.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="⬇️ Download output.csv",
                        data=csv_bytes,
                        file_name="output.csv",
                        mime="text/csv"
                    )

                    # Store in session for word cloud
                    st.session_state['classified_df'] = df_out

# ── COMPONENT 2: Q&A Pipeline ─────────────────────────────────────────────────
with col2:
    st.markdown('<div class="section-header"><h3>🤖 Component 2 – Ask Questions</h3></div>', unsafe_allow_html=True)

    context = st.text_area("📝 Paste a news article here:", height=200,
                           placeholder="Paste the news content you want to ask about...")
    question = st.text_input("❓ Your question:", placeholder="e.g. Who won the match?")

    if st.button("🔍 Get Answer"):
        if not context.strip():
            st.warning("Please paste some news content first.")
        elif not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Finding answer..."):
                qa_model, qa_tokenizer = load_qa()
                answer = get_answer(question, context, qa_model, qa_tokenizer)
                st.success(f"**Answer:** {answer}")

# ── COMPONENT 3: Word Cloud ────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-header"><h3>☁️ Component 3 – Word Cloud Explorer</h3></div>', unsafe_allow_html=True)

wc_col1, wc_col2 = st.columns([1, 2])

with wc_col1:
    wc_source = st.radio("Generate word cloud from:", ["Uploaded classified data", "Custom text"])

    if wc_source == "Custom text":
        custom_text = st.text_area("Enter text:", height=150)
        wc_text = custom_text
    else:
        if 'classified_df' in st.session_state:
            df_wc = st.session_state['classified_df']
            category = st.selectbox("Filter by category:", ["All"] + list(df_wc['class'].unique()))
            if category != "All":
                df_wc = df_wc[df_wc['class'] == category]
            wc_text = " ".join(df_wc['content'].dropna().astype(str).tolist())
        else:
            wc_text = ""
            st.info("Classify a CSV first to enable this option.")

    if st.button("🎨 Generate Word Cloud"):
        if not wc_text.strip():
            st.warning("No text available to generate word cloud.")
        else:
            with wc_col2:
                with st.spinner("Generating..."):
                    clean = preprocess(wc_text)
                    wc = WordCloud(width=700, height=350, background_color='#1a1a2e',
                                   colormap='cool', max_words=100).generate(clean)
                    fig, ax = plt.subplots(figsize=(10, 5))
                    fig.patch.set_facecolor('#1a1a2e')
                    ax.imshow(wc, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)

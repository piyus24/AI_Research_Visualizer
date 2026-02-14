import streamlit as st
import fitz
import spacy
import networkx as nx
import matplotlib.pyplot as plt
from collections import Counter

nlp = spacy.load("en_core_web_sm")

st.set_page_config(page_title="AI Research Paper Visualizer", layout="wide")
st.title("📚 AI Research Paper Visualizer")

uploaded_file = st.file_uploader("Upload Research Paper (PDF)", type=["pdf"])

def extract_text_from_pdf(file):
    text = ""
    pdf = fitz.open(stream=file.read(), filetype="pdf")
    for page in pdf:
        text += page.get_text()
    return text

def summarize_text(text, num_sentences=5):
    doc = nlp(text)
    sentences = list(doc.sents)
    word_freq = Counter([token.text.lower() for token in doc if token.is_alpha and not token.is_stop])

    sentence_scores = {}
    for sent in sentences:
        for word in sent:
            if word.text.lower() in word_freq:
                sentence_scores[sent] = sentence_scores.get(sent, 0) + word_freq[word.text.lower()]

    ranked_sentences = sorted(sentence_scores, key=sentence_scores.get, reverse=True)
    return " ".join([str(ranked_sentences[i]) for i in range(min(num_sentences, len(ranked_sentences)))])

def extract_keywords(text, top_n=15):
    doc = nlp(text)
    words = [token.text.lower() for token in doc if token.is_alpha and not token.is_stop]
    freq = Counter(words)
    return freq.most_common(top_n)

def create_concept_graph(text):
    doc = nlp(text)
    G = nx.Graph()

    for sent in doc.sents:
        entities = [ent.text for ent in sent.ents]
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                G.add_edge(entities[i], entities[j])

    return G

if uploaded_file is not None:
    text = extract_text_from_pdf(uploaded_file)

    st.subheader("🧠 AI Summary")
    summary = summarize_text(text)
    st.write(summary)

    st.subheader("🔑 Key Concepts")
    keywords = extract_keywords(text)
    for word, freq in keywords:
        st.write(f"{word} : {freq}")

    st.subheader("📊 Keyword Chart")
    words = [k[0] for k in keywords]
    freq = [k[1] for k in keywords]

    plt.figure()
    plt.bar(words, freq)
    plt.xticks(rotation=45)
    st.pyplot(plt)

    st.subheader("🔗 Concept Knowledge Graph")
    G = create_concept_graph(text)
    if len(G.nodes) > 0:
        plt.figure(figsize=(8, 6))
        pos = nx.spring_layout(G)
        nx.draw(G, pos, with_labels=True)
        st.pyplot(plt)
    else:
        st.write("Not enough entities found to build graph.")

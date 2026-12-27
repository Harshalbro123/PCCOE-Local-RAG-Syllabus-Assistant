import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import requests
import streamlit as st
from pypdf import PdfReader

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
INDEX_FILE = Path("index.json")


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_pdf(uploaded_file, chunk_size: int = 800, overlap: int = 150) -> list[dict]:
    reader = PdfReader(uploaded_file)
    chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            end = start + chunk_size
            piece = text[start:end].strip()
            if piece:
                chunks.append({"page": page_num, "text": piece})
            start += chunk_size - overlap
    return chunks


def retrieve(query: str, chunks: list[dict], top_k: int = 4) -> list[dict]:
    if not chunks:
        return []
    q_tokens = Counter(tokenize(query))
    if not q_tokens:
        return chunks[:top_k]

    n_docs = len(chunks)
    doc_tokens = [Counter(tokenize(c["text"])) for c in chunks]
    df = Counter()
    for dt in doc_tokens:
        for term in q_tokens:
            if term in dt:
                df[term] += 1

    scored = []
    for c, dt in zip(chunks, doc_tokens):
        score = 0.0
        for term, q_count in q_tokens.items():
            tf = dt.get(term, 0)
            if tf > 0:
                idf = math.log((n_docs + 1) / (df[term] + 1)) + 1.0
                score += (1 + math.log(tf)) * idf * q_count
        if score > 0:
            scored.append((score, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


def ask_ollama(model: str, question: str, context_chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[Page {c['page']}]\n{c['text']}" for c in context_chunks
    )
    prompt = (
        "Answer the question strictly using the provided syllabus context. "
        "Cite page numbers like [Page X]. If the answer is not in the context, "
        "say you could not find it.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )
    resp = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 2048},
        },
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


st.set_page_config(page_title="PCCOE Local RAG", page_icon="📚", layout="wide")
st.title("PCCOE M.Tech AI & DS Syllabus Assistant (Local)")

with st.sidebar:
    model = st.text_input("Ollama Model", value=DEFAULT_MODEL)
    top_k = st.slider("Context Chunks (top_k)", 2, 8, 4)
    pdf_file = st.file_uploader("Upload Syllabus PDF", type=["pdf"])
    if st.button("Index / Re-index PDF"):
        if pdf_file is None:
            st.warning("Upload a PDF first.")
        else:
            with st.spinner("Indexing PDF locally..."):
                chunks = chunk_pdf(pdf_file)
                INDEX_FILE.write_text(
                    json.dumps(chunks, ensure_ascii=False), encoding="utf-8"
                )
            st.success(f"Indexed {len(chunks)} chunks into {INDEX_FILE}.")

if INDEX_FILE.exists():
    chunks = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    st.caption(f"Loaded local index: {len(chunks)} chunks")
else:
    chunks = []
    st.info("Upload your PCCOE syllabus PDF in the sidebar and click **Index / Re-index PDF**.")

question = st.text_input("Ask a question about the syllabus:")
if st.button("Ask") and question.strip():
    if not chunks:
        st.warning("Please index a PDF first.")
    else:
        hits = retrieve(question, chunks, top_k=top_k)
        with st.spinner(f"Thinking with {model}..."):
            try:
                answer = ask_ollama(model, question, hits)
                st.subheader("Answer")
                st.write(answer)
                with st.expander("Retrieved Source Chunks"):
                    for h in hits:
                        st.markdown(f"**Page {h['page']}**")
                        st.text(h["text"])
            except Exception as exc:
                st.error(
                    f"Ollama error: {exc}\n"
                    "Make sure `.\ollama.exe serve` is running in PowerShell Window 1."
                )
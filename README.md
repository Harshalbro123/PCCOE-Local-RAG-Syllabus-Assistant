# PCCOE Local RAG Syllabus Assistant

A lightweight, fully local Retrieval-Augmented Generation (RAG) web app for querying the PCCOE M.Tech. Artificial Intelligence & Data Science syllabus PDF—built to run offline on low-RAM Windows laptops using **Ollama** and **pure-Python TF-IDF retrieval** (no ChromaDB, PyMuPDF, or C++ build tools required).

## Features

- **100% Local & Private:** Runs locally via Ollama (`qwen2.5:1.5b`) on CPU.
- **Zero Heavy Dependencies:** Uses only `streamlit`, `pypdf`, and `requests`.
- **Custom TF-IDF Retrieval:** Chunks the PDF by page with overlap and retrieves the most relevant passages stored in `index.json`.
- **Source Transparency:** Displays retrieved syllabus chunks with page numbers alongside every answer.
- **C: Drive Friendly:** Supports running Ollama and storing models on a separate drive (`F:\Ollama`).

## Tech Stack

- **Frontend:** Streamlit
- **PDF Parsing:** `pypdf`
- **Retrieval:** Pure-Python TF-IDF scoring (`index.json`)
- **LLM Runtime:** Ollama (`qwen2.5:1.5b`, configurable via sidebar or `OLLAMA_MODEL`)

## Project Structure

```text
pccoe-local-rag/
├── app.py              # Streamlit UI, PDF chunking, TF-IDF retriever, Ollama client
├── requirements.txt    # Minimal dependencies (streamlit, pypdf, requests)
├── .gitignore          # Excludes .venv/, cache, and local index files
└── README.md
```

## Setup & Usage (Windows)

### 1. Start the Ollama Server (Terminal 1)
If you installed Ollama in `F:\Ollama` with models in `F:\Ollama\models`:

```powershell
cd F:\Ollama
$env:OLLAMA_MODELS = "F:\Ollama\models"
.\ollama.exe serve
```

Keep this window open in the background.

### 2. Pull the Model (First Time Only — Terminal 2)
```powershell
cd F:\Ollama
$env:OLLAMA_MODELS = "F:\Ollama\models"
.\ollama.exe pull qwen2.5:1.5b
```

### 3. Run the Streamlit App (Terminal 2)
```powershell
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --no-cache-dir -r requirements.txt

$env:OLLAMA_MODEL = "qwen2.5:1.5b"
streamlit run app.py
```

Open `http://localhost:8501`, upload your syllabus PDF in the sidebar, click **Index / Re-index PDF**, and ask questions.

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Local Ollama API endpoint |
| `OLLAMA_MODEL` | `qwen2.5:1.5b` | Model used for answer generation |
| `OLLAMA_MODELS` | *(Ollama default)* | Folder where Ollama stores downloaded models |

## Notes

- Designed for systems with limited RAM (e.g., 6 GB CPU-only laptops) where `chromadb` / `hnswlib` or `numpy` source builds fail.
- First response after startup may take 20–40 seconds on CPU while the model loads into memory.
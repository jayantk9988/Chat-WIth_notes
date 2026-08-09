# 📚 Chat With Notes — Local PDF RAG Pipeline {V1.0}

A lightweight, efficient Retrieval-Augmented Generation (RAG) system built with **LangChain**, **FAISS**, and **Groq**. This application extracts text from local PDF documents, generates vector embeddings once, persists them to disk, and uses Llama 3 on Groq to provide accurate answers based on document context.

---

## ✨ Features

* **Persistent Vector Storage:** Embeddings are generated once and saved locally via FAISS to prevent redundant API/compute calls on future runs.
* **Blazing Fast Inference:** Powered by Groq's LPU infrastructure running `llama-3.3-70b-versatile`.
* **Local Embeddings:** Free, local feature extraction using Hugging Face's `all-MiniLM-L6-v2` transformer model.
* **Hallucination Guardrails:** Low-temperature settings and strict prompt boundaries force the LLM to rely strictly on retrieved document chunks.

---

## 🛠️ Project Structure

```text
chat-with-notes/
├── docs/
│   └── AI-Short-Course-Sample-Material.pdf  # Target PDF document
├── faiss_index/                             # Generated vector database folder
│   ├── index.faiss
│   └── index.pkl
├── .env                                     # Environment variables (API keys)
├── rag.py                                   # Main RAG script
├── requirements.txt                         # Dependencies
└── README.md
```

---

## 🚀 Getting Started

### 1. Prerequisites

Make sure you have **Python 3.10+** installed on your system.

### 2. Installation

Clone this repository and set up a virtual environment:

```bash
# Clone the repository
git clone [https://github.com/your-username/chat-with-notes.git](https://github.com/your-username/chat-with-notes.git)
cd chat-with-notes

# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Mac/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Setup

Create a `.env` file in the root directory and add your Groq API key:

```env
GROQ_API_KEY=gsk_your_actual_groq_api_key_here
```

*(Optional)* If you experience download rate limits from Hugging Face, add your HF token:

```env
HF_TOKEN=hf_your_actual_huggingface_token_here
```

---

## ⚙️ Dependencies (`requirements.txt`)

Ensure your `requirements.txt` includes the following packages:

```text
langchain
langchain-community
langchain-groq
langchain-huggingface
langchain-text-splitters
faiss-cpu
python-dotenv
pypdf
sentence-transformers
```

---

## 🏃 Usage

1. Place your target PDF file inside the `docs/` folder (e.g., `docs/AI-Short-Course-Sample-Material.pdf`).
2. Run the main pipeline:

```bash
python rag.py
```

### How It Works:
* **First Run:** Reads the PDF, splits it into chunks (`chunk_size=500`, `chunk_overlap=100`), creates vector embeddings, and saves the index to `./faiss_index`.
* **Subsequent Runs:** Detects `./faiss_index` on disk, loads the vectors instantly without re-processing the PDF, and queries Groq directly.

---

## 📝 Example Output

```text
Loading existing FAISS index from disk...

Enhanced Final Answer:

Based on the course syllabus, Chapter 10 requires the installation of WEKA Data Mining Software along with Java Runtime Environment (JRE).
```

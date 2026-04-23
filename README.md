# Finance RAG — Financial QA System using SEC 10-K Filings

An independent study project implementing a **Retrieval-Augmented Generation (RAG)** pipeline for financial question answering over SEC 10-K annual reports.

## Overview

This project builds a RAG system that answers financial analyst questions by retrieving relevant context from 10-K filings of five major publicly traded companies — **Apple, Microsoft, Tesla, Google (Alphabet), and Amazon** — and generating answers using GPT-3.5-turbo. We evaluate how two key hyperparameters — **chunk size** and **top-k retrieval count** — affect answer quality and response latency.

**Best result:** chunk_size=256, top-k=3 → accuracy of **0.9**

---

## Pipeline

![Finance RAG Pipeline](rag_pipeline.png)
```
10-K PDFs (Apple, Microsoft, Tesla, Google, Amazon)
    ↓ parser.py        — PyMuPDF text extraction
Chunking
    ↓ chunker.py       — Fixed-size overlapping windows (256/512/1024 tokens)
Embedding
    ↓ embedder.py      — all-MiniLM-L6-v2 → 384-dim vectors
FAISS Index
    ↓ retriever.py     — Top-k nearest neighbor search
GPT-3.5-turbo
    ↓ pipeline.py      — Context-grounded answer generation
Answer
```

---

## Project Structure

```
finance-rag/
├── data/
│   └── financebench.jsonl          # FinanceBench QA dataset
├── docs/                           # 10-K PDF files (download from IR pages below)
├── src/
│   ├── parser.py                   # PDF text extraction
│   ├── chunker.py                  # Text chunking
│   ├── embedder.py                 # Sentence embeddings
│   ├── retriever.py                # FAISS vector search
│   ├── pipeline.py                 # End-to-end QA pipeline
│   ├── experiments.py              # Experiment runner
│   └── save_progress.py            # Save/load chunks and embeddings
├── notebooks/
│   └── experiments.ipynb           # Results visualization
├── results/
│   ├── results.csv                 # Experiment results (90 runs)
│   └── charts.png                  # Latency & accuracy charts
├── report/
│   └── report.pdf                  # Full independent study report
└── README.md
```

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/Yejin-Hwang/finance-rag.git
cd finance-rag

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install pymupdf sentence-transformers faiss-cpu openai pandas matplotlib seaborn jupyter

# 4. Set OpenAI API key
export OPENAI_API_KEY="sk-..."
```

---

## Data

Download the most recent 10-K PDFs and place them in `docs/`:

| Company | IR Page |
|---|---|
| Apple | https://investor.apple.com/sec-filings/default.aspx |
| Microsoft | https://www.microsoft.com/en-us/investor/sec-filings |
| Tesla | https://ir.tesla.com/sec-filings |
| Alphabet / Google | https://abc.xyz/investor/sec-filings/default.aspx |
| Amazon | https://ir.aboutamazon.com/sec-filings/default.aspx |

---

## Corpus Statistics

| Company | Characters | Chunks (256) | Chunks (512) | Chunks (1024) |
|---|---|---|---|---|
| Apple Inc. | 273,800 | 205 | 92 | 44 |
| Amazon.com | 295,287 | 214 | 96 | 46 |
| Alphabet / Google | 356,653 | 262 | 117 | 56 |
| Tesla, Inc. | 473,885 | 350 | 156 | 74 |
| Microsoft Corp. | 510,098 | 354 | 158 | 75 |
| **Total** | **1,909,723** | **1,385** | **619** | **295** |

---

## Usage

```bash
# Step 1: Parse PDFs and save chunks + embeddings (run once)
PYTHONPATH=. python -c "
from src.parser import parse_all_pdfs
from src.chunker import chunk_all_docs
from src.embedder import embed_chunks
from src.save_progress import save_chunks, save_embeddings
docs = parse_all_pdfs('docs')
chunks = chunk_all_docs(docs)
embeddings = embed_chunks(chunks)
save_chunks(chunks)
save_embeddings(embeddings)
"

# Step 2: Test a single query
PYTHONPATH=. python src/pipeline.py

# Step 3: Run all experiments (9 configurations × 10 questions = 90 runs)
PYTHONPATH=. python src/experiments.py

# Step 4: Visualize results
jupyter notebook notebooks/experiments.ipynb
```

---

## Experiments

![Latency and Accuracy Charts](results/charts.png)

| Configuration | Accuracy | Latency (s) |
|---|---|---|
| chunk=256, k=1 | 0.2 | 0.806 |
| chunk=256, k=3 | **0.9** | 0.650 |
| chunk=256, k=5 | 0.8 | 0.568 |
| chunk=512, k=1 | 0.5 | 0.748 |
| chunk=512, k=3 | 0.8 | 0.671 |
| chunk=512, k=5 | 0.8 | 1.029 |
| chunk=1024, k=1 | 0.1 | 1.022 |
| chunk=1024, k=3 | 0.8 | 0.821 |
| chunk=1024, k=5 | 0.8 | 0.728 |

**Key findings:**
- `chunk_size=256, top-k=3` achieved the highest accuracy of 0.9
- `top-k=1` consistently underperformed across all chunk sizes
- Amazon net income was the most challenging query — the figure appears in the Comprehensive Income statement rather than the primary Income Statement

---

## Stack

| Component | Tool |
|---|---|
| PDF Parsing | PyMuPDF (`fitz`) |
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector DB | FAISS (local, CPU) |
| LLM | GPT-3.5-turbo (OpenAI API) |
| Language | Python 3.13 |

---

## Report

Full report available in `report/` — submitted as an independent study project at Texas A&M University-Corpus Christi, Spring 2026.

**Author:** Yejin Hwang, Data Science, TAMUCC  
**Advisor:** Sreelekha Guggilam

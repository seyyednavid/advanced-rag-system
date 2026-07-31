# 🧠 Advanced RAG System with Evaluation & Optimization

An end-to-end **Retrieval-Augmented Generation (RAG)** system designed, evaluated, and optimized using modern techniques.

This project demonstrates the evolution from a **baseline RAG system** to a **hybrid, production-oriented RAG pipeline** using LLM-powered ingestion, hybrid retrieval, enrichment, and reranking.

---

# 🚀 Project Overview

This system improves traditional RAG by introducing:

- LLM-based **semantic chunking**
- **Multi-query retrieval** (original + rewritten)
- **Hybrid search** (vector + BM25)
- **LLM reranking**
- **LLM-based enrichment (product summaries)**

---

# 🧠 Baseline RAG System

### 🔍 Retrieval
- ChromaDB (vector search only)
- OpenAI embeddings (`text-embedding-3-large`)
- Top-K similarity search

### 📦 Chunking
```python
RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200)
```

👉 Fixed-size chunking based on characters (not semantic)

### 🤖 Generation
- Model: `gpt-4.1-nano`
- Input:
  - Retrieved chunks
  - User query
  - Chat history

---

## 📊 Baseline Evaluation

![Baseline](images/Basic_RAG.jpg)

| Metric       | Score |
|-------------|------|
| MRR         | 0.7911 |
| nDCG        | 0.7918 |
| Coverage    | 92.8% |
| Accuracy    | 4.11 |
| Completeness| 3.99 |
| Relevance   | 4.70 |

---

# 🚀 Advanced RAG System (Final Version)

This system introduces a **Hybrid Retrieval + Semantic Chunking + Enrichment + Reranking pipeline**.

---

# 🔹 1. LLM-Based Semantic Chunking (Ingest Phase)

Instead of splitting by characters, documents are processed by an LLM.

### Each chunk includes:
- Headline
- Summary
- Original text

### Key logic:
```python
AVERAGE_CHUNK_SIZE = 100
how_many = (len(document["text"]) // AVERAGE_CHUNK_SIZE) + 1
```

The LLM:
- decides chunk boundaries
- creates overlapping chunks (~25%)
- ensures full document coverage

✔ Meaning-based chunking  
✔ Better embedding quality  
✔ Improves retrieval precision  

---

# 🔹 2. Query Rewriting (LLM)

User queries are rewritten using conversation history:

✔ Resolves pronouns  
✔ Makes queries explicit  
✔ Improves retrieval recall  

---

# 🔹 3. Multi-Query Retrieval

Your system performs retrieval using:

- Original query
- Rewritten query

```python
original_chunks = fetch_context_unranked(question)
rewritten_chunks = fetch_context_unranked(rewritten)
```

✔ Captures multiple query variations  
✔ Improves recall significantly  

---

# 🔹 4. Hybrid Retrieval (Vector + BM25)

You combine:

### 🔹 Vector Search (Semantic)
- OpenAI embeddings
- ChromaDB similarity search

### 🔹 BM25 (Keyword Search)
```python
bm25 = BM25Okapi(tokenized_docs)
```

BM25 helps with:
- exact keywords
- names
- numbers
- salaries
- IDs

✔ Fixes embedding blind spots  
✔ Improves robustness  

---

# 🔹 5. Product Enrichment (LLM)

You generate structured summaries for products:

### Includes:
- Product description
- Features
- Clients (contracts)
- Employees
- Relationships

Stored as:
```json
{ "type": "product_summary" }
```

✔ Enables **multi-hop reasoning**  
✔ Connects entities across documents  

---

# 🔹 6. Metadata Enhancement (Source Injection)

Fix missing metadata:

```python
if "source" not in metadata:
    metadata["source"] = infer_source(text)
```

✔ Improves:
- UI clarity
- Explainability
- Debugging

---

# 🔹 7. LLM Reranking

Chunks are reranked using LLM instead of similarity score:

✔ Prioritizes:
- completeness
- factual relevance
- multi-part coverage

✔ Removes noise  
✔ Improves answer quality  

---

# 🔁 Final Pipeline (Accurate)

```
User Question
    ↓
Query Rewrite (LLM)
    ↓
Multi-Query Retrieval:
    - Vector Search (original + rewritten)
    - BM25 Search (original + rewritten)
    ↓
+ Product Summaries (LLM Enrichment)
    ↓
Deduplication
    ↓
LLM Reranking
    ↓
Top-K Context
    ↓
Final Answer (LLM)
```

---

# 📊 Advanced Evaluation

![Advanced](images/Advanced_RAG.jpg)

| Metric       | Score |
|-------------|------|
| MRR         | **0.8757** |
| nDCG        | **0.8606** |
| Coverage    | **93.8%** |
| Accuracy    | **4.71 / 5** |
| Completeness| **4.21 / 5** |
| Relevance   | **4.73 / 5** |

---

# 📈 Performance Improvement

| Metric | Baseline | Advanced |
|--------|--------|---------|
| MRR    | 0.79   | **0.87** |
| nDCG   | 0.79   | **0.86** |
| Accuracy | 4.11 | **4.71** |
| Completeness | 3.99 | **4.21** |

---

# 📊 Embedding Visualization

## 🔹 HuggingFace (Baseline)

![HF 2D](images/HuggingFaceEmbeddings_all-MiniLM-L6-v2.png)
![HF 3D](images/HuggingFaceEmbeddings_all-MiniLM-L6-v2-3D.png)

---

## 🔹 OpenAI (Advanced)

![OpenAI 2D](images/text-embedding-3-large.png)
![OpenAI 3D](images/text-embedding-3-large-3d.png)

---

## 🔥 Insight

- OpenAI embeddings show **clearer clustering**
- Better topic separation
- Leads to improved retrieval

---

# 🎨 Application UI

![App UI](images/app.jpg)

---

# 🧪 Evaluation Framework

## Retrieval Metrics
- MRR (Mean Reciprocal Rank)
- nDCG (Ranking quality)
- Coverage (%)

## Answer Metrics
- Accuracy (1–5)
- Completeness (1–5)
- Relevance (1–5)

---

# ⚠️ Trade-offs

| Feature | Benefit | Cost |
|--------|--------|------|
| Semantic chunking | Better context | Expensive ingest |
| Query rewriting | Better recall | API calls |
| BM25 | Keyword precision | Extra compute |
| Reranking | High quality | Latency |
| Enrichment | Multi-hop reasoning | Preprocessing |

---

# ▶️ How to Run

### 1. Setup
```
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install
```
pip install -r requirements.txt
```

### 3. Build DB (Semantic Chunking)
```
python pro_implementation/ingest.py
```

### 4. Enrich DB
```
python pro_implementation/enrichment.py
```

### 5. Run App
```
python app.py
```

### 6. Evaluate
```
python evaluator.py
```

---

# 🔐 Environment

```
OPENAI_API_KEY=your_key
```

---

# ✨ Summary

This project demonstrates a **modern, production-grade RAG system**:

✔ LLM-based semantic chunking  
✔ Hybrid retrieval (BM25 + embeddings)  
✔ Multi-query retrieval  
✔ LLM reranking  
✔ Multi-hop reasoning via enrichment  

👉 Result: **Robust, scalable, high-quality RAG pipeline**

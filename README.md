# 🧠 Advanced RAG System with Evaluation & Optimization

An end-to-end **Retrieval-Augmented Generation (RAG)** system designed, evaluated, and optimized using modern techniques.

---

## 🚀 Project Overview

This project demonstrates the evolution from a **baseline RAG system** to a **hybrid, production-ready RAG pipeline**.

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

### 🤖 Generation
- Model: `gpt-4.1-nano`
- Uses retrieved chunks + query + history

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

This system introduces a **Hybrid Retrieval + Enrichment + Reranking pipeline**.

---

## 🔹 Key Improvements

### 1. Query Rewriting (LLM)
- Resolves ambiguity
- Uses conversation history
- Produces clearer retrieval queries

---

### 2. Hybrid Retrieval (Vector + BM25)

This is a **major upgrade** from the baseline.

Your system combines:

- **Vector Search (semantic)**
- **BM25 (keyword-based retrieval)**

```python
bm25 = BM25Okapi(tokenized_docs)
```

#### Why BM25 matters:
- Captures **exact keyword matches**
- Handles:
  - names
  - numbers
  - salaries
  - IDs
- Fixes embedding blind spots

✔ Result: **Better recall + robustness**

---

### 3. Product Enrichment (LLM Summaries)

You generate structured summaries using LLM:

- Product description
- Features
- Clients (contracts)
- Related employees
- Relationships

Stored as:
```json
{ "type": "product_summary" }
```

✔ Enables **multi-hop reasoning**

---

### 4. Metadata Fix (Source Injection)

You solved the "Unknown source" problem:

```python
if "source" not in metadata:
    metadata["source"] = infer_source(text)
```

✔ Improves:
- UI clarity
- Explainability
- Debugging

---

### 5. LLM Reranking

Instead of relying on similarity scores:

- LLM ranks chunks based on:
  - completeness
  - factual relevance
  - multi-part coverage

✔ Removes noise  
✔ Improves answer quality

---

## 🔁 Final Pipeline

```
User Question
    ↓
Query Rewrite
    ↓
Vector Retrieval (Embeddings)
    +
BM25 Retrieval (Keywords)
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

## 📊 Advanced Evaluation

![Advanced](images/Advanced.jpg)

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

### 2D
![HF 2D](images/HuggingFaceEmbeddings_all-MiniLM-L6-v2.png)

### 3D
![HF 3D](images/HuggingFaceEmbeddings_all-MiniLM-L6-v2-3D.png)

---

## 🔹 OpenAI Embeddings (Advanced)

### 2D
![OpenAI 2D](images/text-embedding-3-large.png)

### 3D
![OpenAI 3D](images/text-embedding-3-large-3d.png)

---

## 🔥 Insight

- OpenAI embeddings show **clearer clustering**
- Better topic separation
- Improves retrieval significantly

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
| Query rewriting | Better recall | API calls |
| BM25 | Strong keyword matching | Extra compute |
| Reranking | High precision | Latency |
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

### 3. Build DB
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

This project demonstrates a **modern RAG architecture**:

Baseline → Hybrid Retrieval → Enrichment → Reranking

✔ Semantic + Keyword retrieval (BM25 + Embeddings)  
✔ Multi-hop reasoning via summaries  
✔ Clean metadata & explainable UI  
✔ Strong evaluation improvements  

👉 Result: **Robust, production-ready RAG system**

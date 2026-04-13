# 🧠 Advanced RAG System with Evaluation & Optimization

An end-to-end **Retrieval-Augmented Generation (RAG)** system designed, evaluated, and optimized using modern techniques.

This project demonstrates how to move from a **basic RAG pipeline** to an **advanced, production-ready system** through systematic improvements.

---

## 🚀 Project Overview

This project implements **two versions of a RAG system**:

### 🔹 1. Baseline RAG (LangChain-based)

* Simple chunking
* Single-query retrieval
* No reranking
* Standard embedding-based search

### 🔹 2. Advanced RAG (Custom Implementation)

* Query rewriting (LLM)
* Multi-query retrieval
* LLM-based reranking
* Semantic chunking (LLM-generated)
* Improved evaluation performance

---

## 🧱 Project Structure

```
RAG-PROJECT/
│
├── app.py
├── evaluator.py
│
├── implementation/            # Baseline RAG
│   ├── answer.py
│   └── ingest.py
│
├── pro_implementation/        # 🚀 Advanced RAG
│   ├── answer.py
│   └── ingest.py
│
├── evaluation/
│   ├── eval.py
│   ├── test.py
│   └── tests.jsonl
│
├── knowledge-base/
├── vector_db/
├── preprocessed_db/
├── images/
```

---

# 🧠 Baseline RAG System

The baseline system is implemented using **LangChain** and follows a traditional pipeline.

## 🔍 Retrieval

* Vector store: **ChromaDB**
* Embeddings: `text-embedding-3-large`
* Retrieval: Top-k similarity search

### Chunking Strategy

```python
RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=200
)
```

👉 This method splits text **based on character count**, not semantic meaning.

---

## 🤖 Generation

* Model: `gpt-4.1-nano`
* Input:

  * Retrieved chunks
  * User query
  * Chat history

---

## ⚠️ Limitations of Baseline

* No query optimization
* Retrieval depends only on embedding similarity
* No reranking → irrelevant chunks may appear
* Chunking is not semantic
* Performance limited

---

## 📊 Baseline Evaluation

![Baseline Evaluation](images/Basic_RAG.jpg)

| Metric       | Score    |
| ------------ | -------- |
| MRR          | 0.7911   |
| nDCG         | 0.7918   |
| Coverage     | 92.8%    |
| Accuracy     | 4.11 / 5 |
| Completeness | 3.99 / 5 |
| Relevance    | 4.70 / 5 |

---

# 🚀 Advanced RAG System

The advanced system replaces LangChain with a **custom architecture** and introduces multiple improvements.

---

## 🔹 1. Query Rewriting (LLM)

User query is rewritten to improve retrieval:

```
Original Question → LLM → Optimized Query
```

✔ Improves recall
✔ Handles ambiguous queries

---

## 🔹 2. Multi-Query Retrieval

Two searches are performed:

* Original query
* Rewritten query

Then merged:

```
Query A → Retrieval  
Query B → Retrieval  
→ Merge Results
```

---

## 🔹 3. LLM-Based Reranking

Instead of relying only on vector similarity:

* LLM reorders retrieved chunks based on relevance

✔ Improves precision
✔ Removes noise

---

## 🔹 4. Semantic Chunking (Key Innovation)

Documents are processed by LLM into structured chunks:

* Headline
* Summary
* Original text

```
[Headline]
[Summary]
[Original Content]
```

✔ Captures meaning instead of raw text splitting
✔ Improves embedding quality

---

## 🔹 5. Answer Generation

Final answer is generated using:

* Top-ranked chunks
* Chat history
* System prompt

---

## 📊 Advanced Evaluation

![Advanced Evaluation](images/Advanced_RAG.jpg)

| Metric       | Score        |
| ------------ | ------------ |
| MRR          | **0.8797**   |
| nDCG         | **0.8553**   |
| Coverage     | **95.2%**    |
| Accuracy     | **4.60 / 5** |
| Completeness | **3.75 / 5** |
| Relevance    | **4.55 / 5** |

---

# 📈 Performance Improvement

| Metric    | Baseline | Advanced   | Improvement |
| --------- | -------- | ---------- | ----------- |
| MRR       | 0.7911   | **0.8797** | ⬆️ +11%     |
| nDCG      | 0.7918   | **0.8553** | ⬆️ +8%      |
| Coverage  | 92.8%    | **95.2%**  | ⬆️ +2.4%    |
| Accuracy  | 4.11     | **4.60**   | ⬆️          |
| Relevance | 4.70     | 4.55       | ~           |

---

# 📊 Embedding Visualization (t-SNE)

To analyze embedding quality, we visualize vectors in 2D and 3D.

---

## 🔹 HuggingFace Embeddings (Baseline)

### 2D Visualization

![HF 2D](images/HuggingFaceEmbeddings_all-MiniLM-L6-v2.png)

### 3D Visualization

![HF 3D](images/HuggingFaceEmbeddings_all-MiniLM-L6-v2-3D.png)

---

## 🔹 OpenAI Embeddings (Advanced)

### 2D Visualization

![OpenAI 2D](images/text-embedding-3-large.png)

### 3D Visualization

![OpenAI 3D](images/text-embedding-3-large-3d.png)

---

## 🔥 Insight from Visualization

* OpenAI embeddings show **clearer clustering**
* Better separation between topics
* Leads directly to **better retrieval performance**

---

# 🎨 Application UI

![App UI](images/app.jpg)

---

# 🧪 Evaluation Framework

## 🔍 Retrieval Metrics

* **MRR (Mean Reciprocal Rank)**
* **nDCG (Normalized Discounted Cumulative Gain)**
* **Keyword Coverage (%)**

---

## 🤖 Answer Evaluation

LLM-as-a-Judge evaluates:

* Accuracy (1–5)
* Completeness (1–5)
* Relevance (1–5)

---

# ⚠️ Trade-offs

| Feature           | Benefit           | Cost                    |
| ----------------- | ----------------- | ----------------------- |
| Query rewriting   | Better retrieval  | Extra API call          |
| Reranking         | Higher relevance  | Latency                 |
| Semantic chunking | Better embeddings | Expensive preprocessing |

---

# ▶️ How to Run

### 1. Create environment

```
python -m venv .venv
.venv\Scripts\activate
```

---

### 2. Install dependencies

```
pip install -r requirements.txt
```

---

### 3. Build vector DB

```
python pro_implementation/ingest.py
```

---

### 4. Run chatbot

```
python app.py
```

---

### 5. Run evaluation

```
python evaluator.py
```

---

# 🔐 Environment Variables

Create `.env`:

```
OPENAI_API_KEY=your_api_key_here
```

---

# 🔮 Future Work

* Hybrid retrieval (BM25 + vector)
* Cross-encoder reranking
* Multi-hop reasoning
* Latency optimization
* Caching strategies

---

# ✨ Summary

This project demonstrates a **complete evolution of a RAG system**:

Baseline → Advanced → Measured Improvement

It highlights how:

* Query rewriting
* Reranking
* Semantic chunking

can significantly improve real-world RAG performance.

---

# 🧠 RAG Evaluation & QA System

An end-to-end **Retrieval-Augmented Generation (RAG)** system with:

* 🔍 Semantic search (Chroma vector database)
* 🤖 LLM-based answering (OpenAI)
* 📊 Evaluation framework (retrieval + answer quality)
* 🎨 Interactive UI (Gradio)
* 📈 Embedding visualization (t-SNE)

---

## 🚀 Project Overview

This project implements a complete **RAG pipeline** that:

1. Ingests documents into a vector database
2. Retrieves relevant context using semantic search
3. Generates answers using an LLM
4. Evaluates:

   * Retrieval performance
   * Answer quality using LLM-as-a-judge

The goal is to **analyze how embedding models and retrieval configurations impact performance**.

---

## 🧱 Project Structure

```
RAG-PROJECT/
│
├── app.py
├── evaluator.py
├── requirements.txt
├── .env
│
├── implementation/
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
│
├── images/
└── notebooks/
```

---

## ⚙️ Technologies Used

* LangChain
* ChromaDB
* OpenAI API
* HuggingFace Embeddings
* Gradio
* LiteLLM
* Pydantic
* t-SNE

---

## 🧠 RAG Pipeline

### 🔍 Retrieval

* Vector store: **Chroma**
* Retriever: `k = {3, 5, 10}`

Chunking:

```
RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=200
)
```

---

### 🤖 Generation

* Model: `gpt-4.1-nano`

The system uses:

* Retrieved context
* User query
* Conversation history

✔️ History is merged with the query → improves retrieval relevance.

---

## 📈 Embedding Visualization

To understand embedding quality, we used **t-SNE visualization**.

### 🔹 HuggingFace Embedding (all-MiniLM-L6-v2)

![HF 2D](images/HuggingFaceEmbeddings_all-MiniLM-L6-v2.png)
![HF 3D](images/HuggingFaceEmbeddings_all-MiniLM-L6-v2-3D.png)

---

### 🔹 OpenAI Embedding (text-embedding-3-large)

![OpenAI 2D](images/text-embedding-3-large.png)
![OpenAI 3D](images/text-embedding-3-large-3d.png)

---

### 🔥 Key Insight

* OpenAI embeddings show **clearer clustering**
* Better semantic grouping
* Direct improvement in retrieval quality

---

## 📊 Evaluation Framework

### 🔍 Retrieval Metrics

* **MRR (Mean Reciprocal Rank)**
* **nDCG (Normalized Discounted Cumulative Gain)**
* **Keyword Coverage (%)**

---

### 🤖 Answer Evaluation (LLM-as-a-Judge)

Each answer is evaluated using:

* Accuracy (1–5)
* Completeness (1–5)
* Relevance (1–5)

The LLM compares:

* Generated answer
* Reference answer

---

## 📊 Experimental Results

### 🔹 HuggingFace (all-MiniLM-L6-v2)

| Config          | MRR    | nDCG   | Coverage |
| --------------- | ------ | ------ | -------- |
| k=5, chunk=1000 | 0.7298 | 0.7387 | 83.8%    |
| k=10, chunk=500 | 0.7604 | 0.7657 | 91.9%    |
| k=3, chunk=1667 | 0.7475 | 0.7645 | 83.3%    |

---

### 🔹 OpenAI Embeddings

#### text-embedding-3-small

* MRR: 0.7849
* nDCG: 0.7837
* Coverage: 91.5%

---

### 🏆 Best Model: text-embedding-3-large

* MRR: **0.7849**
* nDCG: **0.7837**
* Coverage: **91.5%**
* Accuracy: **4.11 / 5**
* Completeness: **3.99 / 5**
* Relevance: **4.70 / 5**

---

## 📸 Best Evaluation Result

This configuration achieved the best performance:

* Embedding: `text-embedding-3-large`
* Chunk size: `500`
* Retriever k: `10`

![Best Eval](images/evals_text-embedding-3-large_chunk=500,k=10.jpg)

---

## 🧪 Key Insights

* Higher `k` improves recall but may add noise
* Smaller chunks improve precision
* OpenAI embeddings outperform HuggingFace
* Using history improves retrieval
* Evaluation is essential for tuning RAG

---

## ▶️ How to Run

### 1. Create environment

```
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Build vector DB

```
python implementation/ingest.py
```

### 4. Run chatbot

```
python app.py
```

### 5. Run evaluation dashboard

```
python evaluator.py
```

---

## 🔐 Environment Variables

Create `.env`:

```
OPENAI_API_KEY=your_api_key_here
```

---

## 🔮 Future Work

* Reranking models
* Multi-query retrieval
...


---

## ✨ Summary

This project delivers a **complete RAG system with evaluation and visualization**, demonstrating:

* Retrieval optimization
* LLM reasoning
* Embedding comparison
* Quantitative performance analysis

---

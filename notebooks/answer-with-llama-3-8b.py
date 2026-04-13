from openai import OpenAI
from dotenv import load_dotenv
from chromadb import PersistentClient
from pydantic import BaseModel
from pathlib import Path
import os
import requests

# =========================
# 🔐 ENV
# =========================
load_dotenv(override=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# =========================
# ⚡ MODELS
# =========================
LLM_MODEL = "meta-llama/llama-3-8b-instruct"   # ✅ OpenRouter-compatible
EMBED_MODEL = "text-embedding-3-large"

# =========================
# 📦 DB
# =========================
DB_NAME = str(Path(__file__).parent.parent / "preprocessed_db")
collection_name = "docs"

openai = OpenAI(api_key=OPENAI_API_KEY)

chroma = PersistentClient(path=DB_NAME)
collection = chroma.get_or_create_collection(collection_name)

RETRIEVAL_K = 20
FINAL_K = 10

# =========================
# 🧠 PROMPT
# =========================
SYSTEM_PROMPT = """
You are a knowledgeable assistant for Insurellm.

Use the context to answer accurately.
If unsure, say you don't know.

Context:
{context}
"""

# =========================
# 📦 DATA MODEL
# =========================
class Result(BaseModel):
    page_content: str
    metadata: dict


# =========================
# 🔥 SAFE OpenRouter CALL
# =========================
def call_openrouter(messages):
    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": LLM_MODEL,
                "messages": messages,
            },
            timeout=30
        )

        data = response.json()

        # ✅ handle error safely (NO CRASH)
        if "choices" not in data:
            print("\n⚠️ OpenRouter Error:", data)
            return "Model error: unable to generate answer."

        return data["choices"][0]["message"]["content"]

    except Exception as e:
        print("\n⚠️ Exception:", str(e))
        return "Model failed to respond."


# =========================
# 🔎 (اختیاری) QUERY REWRITE
# =========================
def rewrite_query(question):
    prompt = f"""
Rewrite into a short search query.

Return ONLY the query.

Question:
{question}
"""
    return call_openrouter([{"role": "user", "content": prompt}]).strip()


# =========================
# 📚 FETCH CONTEXT
# =========================
def fetch_context_unranked(question):
    query = openai.embeddings.create(
        model=EMBED_MODEL,
        input=[question]
    ).data[0].embedding

    results = collection.query(
        query_embeddings=[query],
        n_results=RETRIEVAL_K
    )

    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append(Result(page_content=doc, metadata=meta))

    return chunks


def fetch_context(question):
    # 🔥 سریع و پایدار (rewrite غیرفعال برای جلوگیری از fail)
    chunks = fetch_context_unranked(question)
    return chunks[:FINAL_K]


# =========================
# 💬 RAG MESSAGE
# =========================
def make_rag_messages(question, history, chunks):
    context = "\n\n".join(chunk.page_content for chunk in chunks)

    return (
        [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
        + history
        + [{"role": "user", "content": question}]
    )


# =========================
# 🤖 ANSWER
# =========================
def answer_question(question: str, history: list[dict] = []):
    chunks = fetch_context(question)
    messages = make_rag_messages(question, history, chunks)

    answer = call_openrouter(messages)

    return answer, chunks
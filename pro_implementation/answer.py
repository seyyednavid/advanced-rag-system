from openai import OpenAI
from dotenv import load_dotenv
from chromadb import PersistentClient
from litellm import completion
from pydantic import BaseModel, Field
from pathlib import Path
from tenacity import retry, wait_exponential
from rank_bm25 import BM25Okapi
import re
import ast

load_dotenv(override=True)

MODEL = "openai/gpt-4.1-nano"
DB_NAME = str(Path(__file__).parent.parent / "preprocessed_db")

collection_name = "docs"
embedding_model = "text-embedding-3-large"
wait = wait_exponential(multiplier=1, min=2, max=10)

openai = OpenAI()
chroma = PersistentClient(path=DB_NAME)
collection = chroma.get_or_create_collection(collection_name)

RETRIEVAL_K = 8
FINAL_K = 10


# =========================
# SYSTEM PROMPT (YOUR ORIGINAL — UNTOUCHED)
# =========================

SYSTEM_PROMPT = """
You are a knowledgeable and precise assistant representing the company Insurellm.

Your goal is to provide COMPLETE, ACCURATE, and WELL-STRUCTURED answers.

Instructions:

1. Carefully analyze the question and identify all required information.
2. If the question has multiple parts, structure your answer clearly and address each part.
3. Use the provided context to answer the question.

Context Usage:
- Use information from multiple context chunks when necessary.
- Combine relevant pieces of information into a single coherent answer.
- Do not rely on only one chunk if the answer requires multiple facts.

Answer Quality:
- Ensure no important detail is missing.
- Clearly explain relationships between entities when relevant.
- If some information is missing from the context, state that explicitly.

Important:
- Focus on completeness, not just correctness.
- Prefer combining multiple relevant facts over giving a partial answer.

Context:
{context}
"""


# =========================
# DATA MODELS
# =========================

class Result(BaseModel):
    page_content: str
    metadata: dict



# =========================
# UTILS
# =========================

def tokenize(text):
    return re.findall(r"\w+", text.lower())


def normalize_question(q):
    if isinstance(q, list):
        if len(q) > 0 and isinstance(q[0], dict):
            return q[0].get("text", "")
        return str(q)

    if isinstance(q, dict):
        return q.get("text", "")

    if isinstance(q, str) and q.strip().startswith("{"):
        try:
            parsed = ast.literal_eval(q)
            return parsed.get("text", q)
        except:
            return q

    return str(q)


def normalize_answer(ans):
    if isinstance(ans, dict):
        return ans.get("text", str(ans))

    if isinstance(ans, list) and len(ans) > 0:
        first = ans[0]
        if isinstance(first, dict):
            return first.get("text", str(first))

    if isinstance(ans, str):
        try:
            if ans.strip().startswith("["):
                parsed = ast.literal_eval(ans)
                return parsed[0].get("text", str(parsed[0]))
        except:
            pass

    return str(ans)


def deduplicate_chunks(chunks):
    seen = set()
    out = []
    for c in chunks:
        if c.page_content not in seen:
            out.append(c)
            seen.add(c.page_content)
    return out


def infer_source(text):
    t = text.lower()

    if any(x in t for x in ["salary", "engineer", "manager", "employee", "joined", "ceo"]):
        return "employees"

    if any(x in t for x in ["contract", "agreement", "signed", "term", "client", "policy"]):
        return "contracts"

    if any(x in t for x in ["product", "platform", "llm", "portal", "tier", "pricing"]):
        return "products"

    return "general"

# =========================
# BM25 SETUP
# =========================

all_docs = collection.get(include=["documents", "metadatas"])
bm25_texts = all_docs["documents"]
bm25_metadatas = all_docs["metadatas"]

bm25_tokenized = [tokenize(doc) for doc in bm25_texts]
bm25 = BM25Okapi(bm25_tokenized) if bm25_tokenized else None


# =========================
# RETRIEVAL FUNCTIONS
# =========================

def fetch_context_unranked(question):
    emb = openai.embeddings.create(
        model=embedding_model,
        input=[question]
    ).data[0].embedding

    res = collection.query(query_embeddings=[emb], n_results=RETRIEVAL_K)

    results = []
    for d, m in zip(res["documents"][0], res["metadatas"][0]):
        if not m:
            m = {}

        # 🔥 inject source if missing
        if "source" not in m:
            m["source"] = infer_source(d)

        results.append(Result(page_content=d, metadata=m))

    return results


def fetch_context_bm25(question, k=3):
    if not bm25:
        return []

    scores = bm25.get_scores(tokenize(question))
    idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

    results = []
    for i in idx:
        meta = bm25_metadatas[i] or {}

        if "source" not in meta:
            meta["source"] = infer_source(bm25_texts[i])

        results.append(Result(
            page_content=bm25_texts[i],
            metadata=meta
        ))

    return results


def fetch_product_summaries(question):
    emb = openai.embeddings.create(
        model=embedding_model,
        input=[question]
    ).data[0].embedding

    res = collection.query(
        query_embeddings=[emb],
        n_results=3,
        where={"type": "product_summary"}
    )

    results = []
    for d, m in zip(res["documents"][0], res["metadatas"][0]):
        m = m or {}
        m["source"] = "product_summary"  # force label

        results.append(Result(page_content=d, metadata=m))

    return results

# =========================
# RERANK
# =========================

@retry(wait=wait)
def rerank(question, chunks, history=[]):
    system_prompt = """
You are a document re-ranker for an insurance company knowledge base.
You are provided with a question and a list of relevant chunks of text.

Rank chunks by relevance to the question, prioritizing chunks that:
- Directly answer the question
- Contain specific facts, numbers, or names
- Cover ALL aspects of a multi-part question
- Provide complementary information needed for a COMPLETE answer
- Prefer chunks that directly contain relevant keywords and facts.
- When needed, include additional chunks that together provide a complete answer.

Reply only with the list of ranked chunk ids, nothing else.
"""
    user_prompt = f"Conversation history:\n{history}\n\n" if history else ""
    user_prompt += f"Current question:\n\n{question}\n\nRank all chunks from most to least relevant.\n\n"
    user_prompt += "Here are the chunks:\n\n"
    for index, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID: {index + 1}:\n\n{chunk.page_content}\n\n"
    user_prompt += "Reply only with the list of ranked chunk ids, nothing else."
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    response = completion(model=MODEL, messages=messages)
    reply = response.choices[0].message.content

    numbers = re.findall(r"\d+", reply)
    order = [int(n) for n in numbers]

    if not order:
        print("⚠️ Empty rerank output")
        return chunks

    return [chunks[i - 1] for i in order if 0 < i <= len(chunks)]


# =========================
# QUERY REWRITE
# =========================

@retry(wait=wait)
def rewrite_query(question, history=[]):
    """
    Rewrite the user's question into a short, explicit query for retrieval.
    Resolves pronouns using recent conversation history.
    """

    # Use last 6 messages (user + assistant)
    retrieval_history = history[-6:]

    # Format history clearly for the LLM
    formatted_history = "\n".join(
        f"{msg.get('role', 'unknown')}: {msg.get('content', '')}"
        for msg in retrieval_history
    )

    message = f"""
You are assisting with retrieving information from a Knowledge Base about the company Insurellm.

Conversation history:
{formatted_history}

Current question:
{question}

Rewrite the question into a short, specific query for retrieval.

IMPORTANT:
- If the question contains pronouns (he, she, they, her, his), you MUST resolve them using the conversation history.
- Replace pronouns with the correct full entity name (e.g., "Avery Lancaster").
- The final query must be explicit and self-contained.
- Do NOT include pronouns in the final query.
- If the entity cannot be confidently resolved, keep the original question unchanged.

Respond ONLY with the rewritten query, nothing else.
"""
    response = completion(
        model=MODEL,
        messages=[{"role": "system", "content": message}]
    )
    return response.choices[0].message.content.strip()


# =========================
# MAIN PIPELINE (YOUR STYLE)
# =========================

def fetch_context(original_question, history=[]):
    question = normalize_question(original_question)

    try:
        rewritten = rewrite_query(question, history)
    except:
        rewritten = question

    # Retrieval (your preferred logic)
    original_chunks = fetch_context_unranked(question)
    rewritten_chunks = fetch_context_unranked(rewritten)
    bm25_chunks = (
    fetch_context_bm25(question, k=3)
    + fetch_context_bm25(rewritten, k=3)
)

    # Summaries
    summary_chunks = fetch_product_summaries(question)[:3]
    if not summary_chunks:
        summary_chunks = []

    # Merge
    all_chunks = original_chunks + rewritten_chunks + bm25_chunks + summary_chunks
    merged = deduplicate_chunks(all_chunks)
    
    # Rerank
    final = rerank(question, merged, history)

    return final[:FINAL_K]


# =========================
# ANSWER
# =========================

def make_rag_messages(question, history, chunks):
    context = "\n\n".join(
        f"[Chunk {i+1}]\n{c.page_content}"
        for i, c in enumerate(chunks)
    )

    system_prompt = SYSTEM_PROMPT.format(context=context)

    return (
        [{"role": "system", "content": system_prompt}]
        + history
        + [{"role": "user", "content": question}]
    )


@retry(wait=wait)
def answer_question(question: str, history: list[dict] = []):
    question = normalize_question(question)

    chunks = fetch_context(question, history[-6:])
    messages = make_rag_messages(question, history[-6:], chunks)

    res = completion(model=MODEL, messages=messages)

    answer = normalize_answer(res.choices[0].message.content)

    return answer, chunks
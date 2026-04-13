import sys
import math
import json
from collections import defaultdict

from pydantic import BaseModel, Field
from litellm import completion
from dotenv import load_dotenv

from evaluation.test import TestQuestion, load_tests
from pro_implementation.answer import answer_question, fetch_context
# from implementation.answer import answer_question, fetch_context

load_dotenv(override=True)

MODEL = "gpt-4.1-nano"


# =========================
# MODELS
# =========================

class RetrievalEval(BaseModel):
    mrr: float
    ndcg: float
    keywords_found: int
    total_keywords: int
    keyword_coverage: float


class AnswerEval(BaseModel):
    feedback: str
    accuracy: float
    completeness: float
    relevance: float


# =========================
# RETRIEVAL METRICS
# =========================

def calculate_mrr(keyword: str, retrieved_docs: list) -> float:
    keyword = keyword.lower()
    for rank, doc in enumerate(retrieved_docs, start=1):
        if keyword in doc.page_content.lower():
            return 1.0 / rank
    return 0.0


def calculate_dcg(relevances: list[int], k: int) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances[:k]))


def calculate_ndcg(keyword: str, retrieved_docs: list, k: int = 10) -> float:
    keyword = keyword.lower()

    relevances = [
        1 if keyword in doc.page_content.lower() else 0
        for doc in retrieved_docs[:k]
    ]

    dcg = calculate_dcg(relevances, k)
    idcg = calculate_dcg(sorted(relevances, reverse=True), k)

    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(test: TestQuestion) -> RetrievalEval:
    docs = fetch_context(test.question)

    mrr_scores = [calculate_mrr(k, docs) for k in test.keywords]
    ndcg_scores = [calculate_ndcg(k, docs) for k in test.keywords]

    keywords_found = sum(1 for s in mrr_scores if s > 0)
    total_keywords = len(test.keywords)

    return RetrievalEval(
        mrr=sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0,
        ndcg=sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0,
        keywords_found=keywords_found,
        total_keywords=total_keywords,
        keyword_coverage=(keywords_found / total_keywords * 100) if total_keywords else 0,
    )


# =========================
# ANSWER EVALUATION (FIXED 🔥)
# =========================

def evaluate_answer(test: TestQuestion):
    generated_answer, retrieved_docs = answer_question(test.question)

    judge_messages = [
        {
            "role": "system",
            "content": """You are an expert evaluator.

You MUST return ONLY valid JSON.

Format:
{
  "feedback": "string",
  "accuracy": number,
  "completeness": number,
  "relevance": number
}

Rules:
- Scores must be between 1 and 5
- Do NOT write anything outside JSON
- No markdown
"""
        },
        {
            "role": "user",
            "content": f"""
Question:
{test.question}

Generated Answer:
{generated_answer}

Reference Answer:
{test.reference_answer}

Evaluate:
- Accuracy
- Completeness
- Relevance
"""
        }
    ]

    response = completion(
        model=MODEL,
        messages=judge_messages,
        temperature=0
    )

    content = response.choices[0].message.content.strip()

    # 🔥 SAFE PARSE
    try:
        data = json.loads(content)
        result = AnswerEval(**data)

    except Exception:
        print("\n⚠️ Failed to parse JSON")
        print("Raw output:\n", content)

        # fallback (never crash)
        result = AnswerEval(
            feedback="Invalid model output",
            accuracy=1,
            completeness=1,
            relevance=1
        )

    return result, generated_answer, retrieved_docs


# =========================
# RUNNERS
# =========================

def evaluate_all_retrieval():
    tests = load_tests()
    total = len(tests)

    for i, test in enumerate(tests):
        yield test, evaluate_retrieval(test), (i + 1) / total


def evaluate_all_answers():
    tests = load_tests()
    total = len(tests)

    for i, test in enumerate(tests):
        yield test, evaluate_answer(test)[0], (i + 1) / total


# =========================
# CLI
# =========================

def run_cli_evaluation(idx: int):
    tests = load_tests()

    if idx < 0 or idx >= len(tests):
        print("Invalid test index")
        sys.exit(1)

    test = tests[idx]

    print(f"\n{'='*60}")
    print(f"Test #{idx}")
    print(f"{'='*60}")
    print(test.question)

    print("\n--- Retrieval ---")
    r = evaluate_retrieval(test)
    print(f"MRR: {r.mrr:.4f}")
    print(f"nDCG: {r.ndcg:.4f}")
    print(f"Coverage: {r.keyword_coverage:.1f}%")

    print("\n--- Answer ---")
    a, gen, _ = evaluate_answer(test)

    print("\nGenerated:\n", gen)
    print("\nFeedback:\n", a.feedback)
    print(f"\nAccuracy: {a.accuracy}/5")
    print(f"Completeness: {a.completeness}/5")
    print(f"Relevance: {a.relevance}/5")


def main():
    if len(sys.argv) != 2:
        print("Usage: python eval.py <index>")
        return

    run_cli_evaluation(int(sys.argv[1]))


if __name__ == "__main__":
    main()
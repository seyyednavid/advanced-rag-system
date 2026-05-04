from chromadb import PersistentClient
from openai import OpenAI
from pathlib import Path
from litellm import completion
import uuid

openai = OpenAI()

DB_NAME = str(Path(__file__).parent / "preprocessed_db")
collection_name = "docs"

chroma = PersistentClient(path=DB_NAME)
collection = chroma.get_or_create_collection(collection_name)

# Load data
all_docs = collection.get(include=["documents", "metadatas"])
texts = all_docs.get("documents", [])
metas = all_docs.get("metadatas", [])

print("\n🔍 DEBUG: Sample metadata")
for i in range(min(5, len(metas))):
    print(metas[i])


def create_product_summaries():
    summaries = []

    # ✅ ULTRA ROBUST DETECTION (this fixes your issue permanently)
    products = [
        meta for meta in metas
        if (
            (meta.get("type") and "product" in meta.get("type").lower())
            or
            ("product" in meta.get("source", "").lower())
        )
    ]

    print(f"\n🔍 Found {len(products)} product documents")

    if not products:
        print("❌ No product documents found — CHECK ABOVE DEBUG OUTPUT")
        return summaries

    # Extract product names
    product_names = set(
        Path(meta.get("source", "")).stem for meta in products
    )

    print(f"📦 Product names detected: {product_names}")

    for product_name in product_names:
        print(f"\n⚙️ Processing product: {product_name}")

        related_texts = [
            text for text, meta in zip(texts, metas)
            if (
                product_name.lower() in meta.get("source", "").lower()
                or product_name.lower() in text.lower()
            )
        ]

        print(f"📄 Matched {len(related_texts)} chunks")

        if not related_texts:
            print(f"⚠️ No related texts for {product_name}")
            continue

        combined = "\n\n".join(related_texts)

        if not combined.strip():
            print(f"⚠️ Empty content for {product_name}")
            continue

        prompt = f"""
You are analyzing company data for Insurellm.

Create a structured summary for product: {product_name}

Your summary MUST include:
- What the product is
- Key features
- Clients using it (from contracts)
- Related employees
- Clear relationships between all entities

IMPORTANT:
- Combine multiple documents
- Be explicit about relationships
- Be complete

DATA:
{combined}
"""

        try:
            response = completion(
                model="openai/gpt-4.1-nano",
                messages=[{"role": "user", "content": prompt}]
            )

            summary_text = response.choices[0].message.content.strip()

            if summary_text:
                summaries.append({
                    "text": summary_text,
                    "product": product_name
                })
            else:
                print(f"⚠️ Empty LLM output for {product_name}")

        except Exception as e:
            print(f"❌ Error generating summary for {product_name}: {e}")

    print(f"\n✅ Created {len(summaries)} summaries")
    return summaries


def add_summaries_to_db(summaries):
    if not summaries:
        print("❌ No summaries → skipping embeddings")
        return

    texts_to_embed = [s["text"] for s in summaries if s["text"].strip()]

    if not texts_to_embed:
        print("❌ All summaries empty → skipping embeddings")
        return

    print(f"\n🔢 Creating embeddings for {len(texts_to_embed)} summaries...")

    try:
        emb = openai.embeddings.create(
            model="text-embedding-3-large",
            input=texts_to_embed
        ).data
    except Exception as e:
        print(f"❌ Embedding error: {e}")
        return

    vectors = [e.embedding for e in emb]

    ids = [f"summary_{uuid.uuid4()}" for _ in texts_to_embed]

    metadatas = [
        {"type": "product_summary", "product": s["product"]}
        for s in summaries
    ]

    collection.add(
        ids=ids,
        embeddings=vectors,
        documents=texts_to_embed,
        metadatas=metadatas
    )

    print(f"🚀 Added {len(texts_to_embed)} summaries to DB")


if __name__ == "__main__":
    print("🚀 Starting enrichment...\n")

    summaries = create_product_summaries()
    add_summaries_to_db(summaries)

    print("\n🎉 Done!")
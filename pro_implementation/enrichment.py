from chromadb import PersistentClient
from openai import OpenAI
from pathlib import Path
from litellm import completion
import uuid

openai = OpenAI()

DB_NAME = str(Path(__file__).parent.parent / "preprocessed_db")
collection_name = "docs"

chroma = PersistentClient(path=DB_NAME)
collection = chroma.get_or_create_collection(collection_name)

# Load existing data
all_docs = collection.get(include=["documents", "metadatas"])
texts = all_docs["documents"]
metas = all_docs["metadatas"]


def create_product_summaries():
    summaries = []

    # 🔥 robust product detection
    products = [
        meta for meta in metas
        if "product" in meta.get("source", "").lower()
    ]

    print(f"🔍 Found {len(products)} product documents")

    if not products:
        print("❌ No product documents found — check your metadata")
        return summaries

    # extract unique product names
    product_names = set(
        Path(meta["source"]).stem for meta in products
    )

    print(f"📦 Product names detected: {product_names}")

    for product_name in product_names:
        print(f"\n⚙️ Processing product: {product_name}")

        # 🔥 improved matching
        related_texts = [
            text for text, meta in zip(texts, metas)
            if product_name.lower() in meta.get("source", "").lower()
            or product_name.lower() in text.lower()
        ]

        print(f"📄 Matched {len(related_texts)} chunks")

        if not related_texts:
            print(f"⚠️ No related texts found for {product_name}")
            continue

        combined = "\n\n".join(related_texts)

        if not combined.strip():
            print(f"⚠️ Empty combined text for {product_name}")
            continue

        # 🔥 improved prompt (better spanning + holistic)
        prompt = f"""
You are analyzing company data for Insurellm.

Create a structured summary for product: {product_name}

Your summary MUST include:
1. What the product is
2. Key features
3. Clients using this product (from contracts)
4. Any related employees (if mentioned)
5. Clear relationships between entities

IMPORTANT:
- Combine information from multiple documents
- Be explicit about relationships (who uses what, who works on what)

DATA:
{combined}
"""

        response = completion(
            model="openai/gpt-4.1-nano",
            messages=[{"role": "user", "content": prompt}]
        )

        summary_text = response.choices[0].message.content

        summaries.append({
            "text": summary_text,
            "product": product_name
        })

    print(f"\n✅ Created {len(summaries)} summaries")
    return summaries


def add_summaries_to_db(summaries):
    if not summaries:
        print("❌ No summaries to add — skipping embedding step")
        return

    texts = [s["text"] for s in summaries]

    print(f"🔢 Creating embeddings for {len(texts)} summaries...")

    emb = openai.embeddings.create(
        model="text-embedding-3-large",
        input=texts
    ).data

    vectors = [e.embedding for e in emb]

    # 🔥 safe unique IDs
    ids = [f"summary_{uuid.uuid4()}" for _ in texts]

    metadatas = [
        {"type": "product_summary", "product": s["product"]}
        for s in summaries
    ]

    collection.add(
        ids=ids,
        embeddings=vectors,
        documents=texts,
        metadatas=metadatas
    )

    print(f"🚀 Added {len(texts)} summaries to database")


# 🔥 MAIN
if __name__ == "__main__":
    print("🚀 Starting enrichment process...\n")

    summaries = create_product_summaries()
    add_summaries_to_db(summaries)

    print("\n🎉 Enrichment complete!")
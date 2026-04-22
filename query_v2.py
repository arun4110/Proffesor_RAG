# query_v2.py — GPU-accelerated RAG query (sentence-transformers + Ollama LLM)

import requests
import torch
import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_DIR      = "chroma_db"
OLLAMA_CHAT_URL = "http://localhost:11434/api/generate"
EMBED_MODEL     = "nomic-ai/nomic-embed-text-v1"   # same model as embed_v2.py
CHAT_MODEL      = "llama3.1:8b"
COLLECTION_NAME = "teaching_videos_v2"
TOP_K           = 5

# ── Device Selection ──────────────────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = "cuda"
    print(f"✓ GPU detected : {torch.cuda.get_device_name(0)}")
else:
    DEVICE = "cpu"
    print("⚠  No GPU found — running on CPU")
print(f"  Using device : {DEVICE}\n")

# ── Load Embedding Model onto GPU ─────────────────────────────────────────────
print(f"Loading embedding model on {DEVICE}...")
embed_model = SentenceTransformer(EMBED_MODEL, device=DEVICE, trust_remote_code=True)
if DEVICE == "cuda":
    embed_model = embed_model.half()   # fp16 — consistent with embed_v2.py
print("✓ Embedding model ready!\n")

# ── Load ChromaDB ─────────────────────────────────────────────────────────────
client     = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_collection(COLLECTION_NAME)
print(f"✓ Loaded collection '{COLLECTION_NAME}' with {collection.count()} chunks.\n")

def get_embedding(text: str) -> list[float]:
    """Embed a single query string on GPU."""
    embedding = embed_model.encode(
        text,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embedding.tolist()

def retrieve_chunks(question: str, top_k: int = TOP_K) -> list[dict]:
    emb     = get_embedding(question)
    results = collection.query(
        query_embeddings=[emb],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        chunks.append({
            "text"       : doc,
            "title"      : meta["title"],
            "number"     : meta["number"],
            "start"      : meta["start"],
            "end"        : meta["end"],
            "similarity" : round(1 - dist, 3)
        })
    return chunks

def generate_answer(question: str, chunks: list[dict]) -> str:
    context = "\n\n---\n\n".join([
        f"[Video {c['number']}: {c['title']} | {c['start']}s to {c['end']}s]\n{c['text']}"
        for c in chunks
    ])

    prompt = f"""You are a helpful teaching assistant for a Neural Networks course.
A student has asked a question. Use the transcript excerpts below to give a clear,
detailed answer. The transcripts are from video lectures, so treat them as authoritative.
DO NOT say "the context doesn't explicitly state" — extract and explain what IS there.
If multiple chunks mention the same concept, synthesize them into one clear explanation.

TRANSCRIPT EXCERPTS:
{context}

STUDENT QUESTION: {question}

Give a clear, educational answer based on the transcripts above:"""

    response = requests.post(OLLAMA_CHAT_URL, json={
        "model"  : CHAT_MODEL,
        "prompt" : prompt,
        "stream" : False,
        "options": {
            "temperature": 0.3,
            "num_predict": 512,
        }
    })
    response.raise_for_status()
    return response.json()["response"]

# ── Interactive Loop ──────────────────────────────────────────────────────────
print("=" * 60)
print("RAG Teaching Assistant v2 — Neural Networks Course")
print("Type 'quit' to exit.\n")

while True:
    question = input("Your question: ").strip()
    if question.lower() in ("quit", "exit", "q"):
        print("Goodbye!")
        break
    if not question:
        continue

    print("\nSearching...", end=" ", flush=True)
    chunks = retrieve_chunks(question)
    print(f"Found {len(chunks)} chunks\n")

    for i, c in enumerate(chunks, 1):
        print(f"  {i}. [{c['similarity']}] Video {c['number']}: {c['title']} @ {c['start']}s")

    print("\nGenerating answer...\n")
    answer = generate_answer(question, chunks)
    print("─" * 60)
    print(f"ANSWER:\n{answer}")
    print("─" * 60 + "\n")
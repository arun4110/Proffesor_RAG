# app.py — Flask web UI backend for Neural Networks RAG

import torch
import chromadb
import requests
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sentence_transformers import SentenceTransformer

CHROMA_DIR      = "chroma_db"
OLLAMA_CHAT_URL = "http://localhost:11434/api/generate"
EMBED_MODEL     = "nomic-ai/nomic-embed-text-v1"
CHAT_MODEL      = "llama3.1:8b"
COLLECTION_NAME = "teaching_videos_v2"
TOP_K           = 5

app = Flask(__name__, static_folder="ui")
CORS(app)

# ── Load models once at startup ───────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading embedding model on {DEVICE}...")
embed_model = SentenceTransformer(EMBED_MODEL, device=DEVICE, trust_remote_code=True)
if DEVICE == "cuda":
    embed_model = embed_model.half()
print("✓ Embedding model ready!")

client     = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_collection(COLLECTION_NAME)
print(f"✓ ChromaDB loaded — {collection.count()} chunks\n")

def get_embedding(text):
    return embed_model.encode(
        text, convert_to_numpy=True, normalize_embeddings=True
    ).tolist()

def retrieve_chunks(question, top_k=TOP_K):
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

def generate_answer(question, chunks):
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
        "options": {"temperature": 0.3, "num_predict": 512}
    })
    response.raise_for_status()
    return response.json()["response"]

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("ui", "index.html")

@app.route("/api/ask", methods=["POST"])
def ask():
    data     = request.json
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "Empty question"}), 400

    chunks = retrieve_chunks(question)
    answer = generate_answer(question, chunks)

    return jsonify({
        "answer": answer,
        "sources": [
            {
                "title"      : c["title"],
                "number"     : c["number"],
                "start"      : c["start"],
                "end"        : c["end"],
                "similarity" : c["similarity"]
            }
            for c in chunks
        ]
    })

@app.route("/api/status")
def status():
    return jsonify({
        "device"    : DEVICE,
        "chunks"    : collection.count(),
        "model"     : CHAT_MODEL,
        "embed"     : EMBED_MODEL,
    })

if __name__ == "__main__":
    print("🚀 Starting server at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)

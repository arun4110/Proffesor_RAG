# embed_v2.py — GPU-accelerated embeddings using sentence-transformers
# Replaces Ollama HTTP calls with direct CUDA inference on your RTX 3050
# Install: pip install sentence-transformers chromadb torch

import json
import os
import torch
import chromadb
from sentence_transformers import SentenceTransformer

JSONS_DIR        = "jsons"
CHROMA_DIR       = "chroma_db"
EMBED_MODEL      = "nomic-ai/nomic-embed-text-v1"   # same model, GPU-native
COLLECTION_NAME  = "teaching_videos_v2"
MERGE_WINDOW     = 5     # same chunking logic as before
BATCH_SIZE       = 64    # GPU can handle large batches — much faster than 20

# ── Device Selection ──────────────────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"✓ GPU detected : {gpu_name}")
    print(f"  VRAM         : {vram_gb:.1f} GB")
else:
    DEVICE = "cpu"
    print("⚠  No GPU found — running on CPU (slower)")
print(f"  Using device : {DEVICE}\n")

# ── Load Embedding Model onto GPU ─────────────────────────────────────────────
print(f"Loading embedding model '{EMBED_MODEL}' on {DEVICE}...")
model = SentenceTransformer(EMBED_MODEL, device=DEVICE, trust_remote_code=True)
# Use fp16 on GPU to halve VRAM usage and speed up inference
if DEVICE == "cuda":
    model = model.half()
print(f"✓ Model ready!\n")

def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts directly on GPU — returns list of float lists."""
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,   # cosine similarity needs normalized vectors
    )
    return embeddings.tolist()

# ── Init ChromaDB ─────────────────────────────────────────────────────────────
print(f"Initializing ChromaDB at '{CHROMA_DIR}'...")
client     = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)
print(f"✓ Collection '{COLLECTION_NAME}' ready. Existing docs: {collection.count()}\n")

# ── Load and Merge Chunks ─────────────────────────────────────────────────────
json_files = sorted([f for f in os.listdir(JSONS_DIR) if f.endswith(".json")])
print(f"Found {len(json_files)} JSON files. Merging every {MERGE_WINDOW} segments.")
print(f"Batch size : {BATCH_SIZE} chunks per GPU call\n")
print("=" * 60)

total_added = 0

for json_file in json_files:
    with open(os.path.join(JSONS_DIR, json_file), "r", encoding="utf-8") as f:
        data = json.load(f)

    segments = data.get("chunks", [])
    if not segments:
        print(f"SKIP (no chunks): {json_file}")
        continue

    # Slide a window of MERGE_WINDOW over the segments
    merged_chunks = []
    for i in range(0, len(segments), MERGE_WINDOW):
        window = segments[i : i + MERGE_WINDOW]
        merged_text = " ".join([s["text"] for s in window])
        merged_chunks.append({
            "number" : window[0]["number"],
            "title"  : window[0]["title"],
            "start"  : window[0]["start"],
            "end"    : window[-1]["end"],
            "text"   : merged_text
        })

    print(f"\nProcessing: {json_file}")
    print(f"  {len(segments)} segments → {len(merged_chunks)} merged chunks")

    # Filter out already-embedded chunks
    ids_to_add   = []
    texts_to_add = []
    metas_to_add = []

    for idx, chunk in enumerate(merged_chunks):
        chunk_id = f"v2_{chunk['number']}_{idx}"
        existing = collection.get(ids=[chunk_id])
        if existing["ids"]:
            continue
        ids_to_add.append(chunk_id)
        texts_to_add.append(chunk["text"])
        metas_to_add.append({
            "number" : chunk["number"],
            "title"  : chunk["title"],
            "start"  : chunk["start"],
            "end"    : chunk["end"],
        })

    if not ids_to_add:
        print(f"  ✓ Already embedded, skipping.")
        continue

    # Show VRAM before embedding
    if DEVICE == "cuda":
        mem_used = torch.cuda.memory_allocated(0) / 1024**2
        print(f"  GPU VRAM in use : {mem_used:.0f} MB")

    # ── Embed in large GPU batches ─────────────────────────────────────────
    for batch_start in range(0, len(ids_to_add), BATCH_SIZE):
        batch_ids   = ids_to_add  [batch_start : batch_start + BATCH_SIZE]
        batch_texts = texts_to_add[batch_start : batch_start + BATCH_SIZE]
        batch_metas = metas_to_add[batch_start : batch_start + BATCH_SIZE]

        batch_num = batch_start // BATCH_SIZE + 1
        total_batches = (len(ids_to_add) + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"  Embedding batch {batch_num}/{total_batches} "
              f"({len(batch_ids)} chunks) on {DEVICE}...", end=" ", flush=True)

        embeddings = get_embeddings_batch(batch_texts)

        collection.add(
            ids        = batch_ids,
            embeddings = embeddings,
            documents  = batch_texts,
            metadatas  = batch_metas
        )
        total_added += len(batch_ids)
        print("✓")

    # Free GPU cache after each file
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

print("\n" + "=" * 60)
print(f"✓ Done! Chunks added this run : {total_added}")
print(f"  Total in ChromaDB          : {collection.count()}")
print(f"  (Old collection 'teaching_videos' still intact)")
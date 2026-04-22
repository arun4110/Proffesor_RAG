<div align="center">

# 🧠 Neural Networks RAG Teaching Assistant

**A fully local, GPU-accelerated AI assistant trained on your own video lectures.**  
Ask any question — get answers grounded directly in course transcripts.

<br>

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_DB-FF6B35?style=for-the-badge)](https://trychroma.com)
[![Ollama](https://img.shields.io/badge/Ollama-Llama_3.1-7C3AED?style=for-the-badge)](https://ollama.ai)
[![Flask](https://img.shields.io/badge/Flask-Web_UI-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

<br>

> 💡 **100% local** · No API keys · No cloud · Your data stays on your machine

</div>

---

## ✨ What It Does

You have a folder of lecture videos. This system:

1. **Transcribes** them using OpenAI Whisper running on your GPU
2. **Embeds** the transcripts into a local vector database (ChromaDB)
3. **Answers** questions using semantic search + Llama 3.1, grounded in the actual lecture content

No hallucinations about things the lectures didn't cover — every answer cites the exact video and timestamp.

---

## 🔁 Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                        INDEXING  (run once)                         │
└─────────────────────────────────────────────────────────────────────┘

  📁 videos/                📁 audios/               📁 jsons/
  ┌──────────┐  convert.py  ┌──────────┐ mp3_to_json  ┌──────────┐
  │  .mp4    │ ──────────►  │  .mp3    │ ───────────►  │  .json   │
  │  .webm   │   (ffmpeg)   │          │  (Whisper GPU) │ chunks   │
  │  .mkv    │              │          │               │ + text   │
  └──────────┘              └──────────┘               └──────────┘
                                                            │
                                                   embed_v2.py
                                                  (nomic-embed GPU)
                                                            │
                                                            ▼
                                                   📦 chroma_db/
                                                   ┌──────────────┐
                                                   │ Vector Store │
                                                   │  355 chunks  │
                                                   │cosine index  │
                                                   └──────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                        QUERYING  (interactive)                      │
└─────────────────────────────────────────────────────────────────────┘

  ❓ Question
       │
       ▼
  [nomic-embed GPU]          [ChromaDB]              [Ollama LLM]
  ┌────────────┐   cosine    ┌──────────┐  top-5     ┌──────────┐
  │  Embed     │ ──────────► │ Retrieve │ ─────────► │ Generate │ ──► 💬 Answer
  │  query     │   search    │  chunks  │  + context │  answer  │
  └────────────┘             └──────────┘            └──────────┘
                                                            │
                                                            ▼
                                                   🌐 Flask + HTML UI
                                                   http://localhost:5000
```

---

## 🚀 Quick Start

### Prerequisites

| Tool | Purpose | Install |
|------|---------|---------|
| Python 3.10+ | Runtime | [python.org](https://python.org) |
| NVIDIA GPU + CUDA | Fast inference | [nvidia.com](https://nvidia.com/cuda) |
| Ollama | Local LLM server | [ollama.ai](https://ollama.ai) |
| ffmpeg | Video → audio | [ffmpeg.org](https://ffmpeg.org) |

### 1 · Clone & set up environment

```bash
git clone https://github.com/arun4110/Proffesor_RAG.git
cd Proffesor_RAG

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / Mac

pip install -r requirements.txt
```

### 2 · Pull the LLM

```bash
ollama pull llama3.1:8b
```

### 3 · Add your videos

Place video files into the `videos/` folder and name them sequentially:

```
videos/
├── 01_Introduction to Neural Networks.mp4
├── 02_Backpropagation Main Ideas.mp4
├── 03_The Chain Rule.mp4
└── ...
```

### 4 · Run the pipeline

```bash
# Step 1 — Convert videos to MP3
python convert.py

# Step 2 — Transcribe with Whisper (GPU)
python mp3_to_json.py

# Step 3 — Embed into ChromaDB (GPU)
python embed_v2.py

# Step 4 — Start Ollama (in a separate terminal)
ollama serve

# Step 5 — Launch the web UI
python app.py
```

Open **http://localhost:5000** in your browser. 🎉

> **CLI alternative:** `python query_v2.py` for a terminal-based interface.

---

## 📁 Project Structure

```
Proffesor_RAG/
│
├── 🔧  convert.py          # Video → MP3  (ffmpeg)
├── 🎙️  mp3_to_json.py      # MP3  → JSON transcripts  (Whisper GPU)
├── 🔢  embed_v2.py         # JSON → ChromaDB vector store  (nomic-embed GPU)
├── 💬  query_v2.py         # CLI query interface
├── 🌐  app.py              # Flask web server + HTML UI  ← main interface
│
├── 📄  requirements.txt
├── 📄  README.md
├── 📄  .gitignore
│
├── 📁  videos/             # ← put your .mp4/.webm files here  (git-ignored)
├── 📁  audios/             # generated MP3s  (git-ignored)
├── 📁  jsons/              # generated transcripts  (git-ignored)
└── 📁  chroma_db/          # vector database  (git-ignored)
```

---

## ⚙️ Configuration

All settings live at the top of each script — no config files needed.

| File | Setting | Default | Description |
|------|---------|---------|-------------|
| `mp3_to_json.py` | `WHISPER_MODEL` | `small` | Whisper model size (`tiny`/`small`/`medium`/`large`) |
| `embed_v2.py` | `MERGE_WINDOW` | `5` | Segments merged per chunk (≈ 20–30s of speech) |
| `embed_v2.py` | `BATCH_SIZE` | `64` | GPU batch size for embedding |
| `app.py` | `CHAT_MODEL` | `llama3.1:8b` | Ollama model for answer generation |
| `app.py` | `TOP_K` | `5` | Number of chunks retrieved per query |

---

## 🛠️ Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| **Speech-to-Text** | OpenAI Whisper `small` | Fast, accurate, runs locally on GPU |
| **Embeddings** | `nomic-ai/nomic-embed-text-v1` | High quality, GPU-native via sentence-transformers |
| **Vector DB** | ChromaDB (persistent) | Zero-config local vector store with cosine similarity |
| **LLM** | Llama 3.1 8B via Ollama | Fully local, no API key, great instruction following |
| **Web UI** | Flask + HTML/CSS/JS | Lightweight custom UI served locally |
| **GPU** | PyTorch + CUDA | fp16 inference, 64-chunk batches |

---

## 💡 How the RAG Works

**Chunking strategy** — Raw Whisper segments are ~4s each. We merge 5 consecutive segments into one chunk (≈20–30 seconds of speech, ≈3–5 sentences). This gives the embeddings enough context to capture complete ideas rather than sentence fragments.

**Embedding** — Each chunk is embedded using `nomic-embed-text-v1` directly on the GPU with fp16 precision. No HTTP overhead, no Ollama round-trips — pure CUDA tensor ops. The RTX 3050 handles all 355 chunks in seconds.

**Retrieval** — At query time the question is embedded with the same model, then ChromaDB performs a cosine similarity search and returns the top-5 most relevant chunks along with their video number and timestamp.

**Generation** — The 5 chunks are formatted into a structured prompt and sent to Llama 3.1 via Ollama. The prompt explicitly instructs the model to synthesize across chunks and not hedge with phrases like "the context doesn't say."

---

## 📸 Screenshot

> Flask web UI with chat history, source citations, and suggested questions in the sidebar.

---

## 🗺️ Roadmap

- [ ] Streaming responses (token-by-token output)
- [ ] Timestamp-based video deep links
- [ ] Support for YouTube URL ingestion
- [ ] Multi-course / multi-collection support
- [ ] Re-ranking with cross-encoder for better retrieval

---

## 📝 License

MIT — do whatever you want with it.

---

<div align="center">

Built with ❤️ using Whisper · ChromaDB · Llama 3.1 · Flask · HTML

</div>
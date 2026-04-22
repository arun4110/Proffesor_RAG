# mp3_to_json.py — Transcribe all MP3s using Whisper on GPU (RTX 3050)

import whisper
import json
import os
import torch

AUDIOS_DIR       = "audios"
JSONS_DIR        = "jsons"
WHISPER_MODEL    = "small"      # small is perfect for 6GB GPU — fast & accurate
WHISPER_LANGUAGE = "en"
WHISPER_TASK     = "transcribe"

os.makedirs(JSONS_DIR, exist_ok=True)

# ── Device Selection ──────────────────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = "cuda"
    print(f"✓ GPU detected: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM available: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    DEVICE = "cpu"
    print("⚠ No GPU found, running on CPU (will be slower)")

print(f"  Using device: {DEVICE}\n")

# ── Load Whisper Model ────────────────────────────────────────────────────────
print(f"Loading Whisper '{WHISPER_MODEL}' model on {DEVICE}...")
model = whisper.load_model(WHISPER_MODEL, device=DEVICE)
print(f"✓ Model loaded!\n")

# ── Get Audio Files ───────────────────────────────────────────────────────────
audio_files = sorted([
    f for f in os.listdir(AUDIOS_DIR)
    if f.endswith(".mp3")
])

if not audio_files:
    print("✗ No MP3 files found in audios/ folder!")
    exit()

print(f"Found {len(audio_files)} MP3 files to transcribe.\n")
print("=" * 60)

# ── Transcribe Each File ──────────────────────────────────────────────────────
for i, audio_file in enumerate(audio_files, start=1):
    output_path = os.path.join(JSONS_DIR, audio_file + ".json")

    if os.path.exists(output_path):
        print(f"[{i}/{len(audio_files)}] SKIP (already done): {audio_file}")
        continue

    # Parse number and title from "01_Title Name.mp3"
    name  = audio_file[:-4]          # strip .mp3
    parts = name.split("_", 1)
    number = parts[0]                # "01"
    title  = parts[1] if len(parts) > 1 else name

    print(f"\n[{i}/{len(audio_files)}] Transcribing: {audio_file}")
    print(f"  Video #{number}: {title}")

    try:
        # Show GPU memory before transcription
        if DEVICE == "cuda":
            mem_used = torch.cuda.memory_allocated(0) / 1024**2
            print(f"  GPU VRAM used: {mem_used:.0f} MB")

        result = model.transcribe(
            audio           = os.path.join(AUDIOS_DIR, audio_file),
            language        = WHISPER_LANGUAGE,
            task            = WHISPER_TASK,
            word_timestamps = False,
            verbose         = False,
            fp16            = (DEVICE == "cuda"),  # fp16 speeds up GPU inference
        )

        # Build chunks from Whisper segments
        chunks = []
        for seg in result["segments"]:
            chunks.append({
                "number" : number,
                "title"  : title,
                "start"  : round(seg["start"], 2),
                "end"    : round(seg["end"],   2),
                "text"   : seg["text"].strip()
            })

        data = {
            "chunks" : chunks,
            "text"   : result["text"]
        }

        # Save JSON
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"  ✓ Done! Saved {len(chunks)} chunks → {output_path}")

        # Clear GPU cache after each file
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    except Exception as e:
        print(f"  ✗ Failed: {e}")
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
json_files = sorted(os.listdir(JSONS_DIR))
print(f"✓ Transcription complete! Total JSON files: {len(json_files)}")
for f in json_files:
    print(f"  • {f}")
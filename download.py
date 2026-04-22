# download.py — Download exactly 10 StatQuest Deep Learning videos

import yt_dlp
import os

# ── Config ────────────────────────────────────────────────────────────────────
OUTPUT_DIR = "videos"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Exactly 10 StatQuest Neural Network videos (in order)
VIDEO_URLS = [
    "https://www.youtube.com/watch?v=CqOfi41LfDw",  # 01 - Neural Networks Pt.1: Inside the Black Box
    "https://www.youtube.com/watch?v=IN2XmBBl4jY",  # 02 - Neural Networks Pt.2: Backpropagation Main Ideas
    "https://www.youtube.com/watch?v=iyn2zdALii8",  # 03 - Backpropagation Details Pt.1
    "https://www.youtube.com/watch?v=GKZoOHXGcEc",  # 04 - Backpropagation Details Pt.2
    "https://www.youtube.com/watch?v=68BZ5f7nvz8",  # 05 - Neural Networks Pt.3: ReLU In Action
    "https://www.youtube.com/watch?v=83LYR-1IcjA",  # 06 - Neural Networks Pt.4: Multiple Inputs & Outputs
    "https://www.youtube.com/watch?v=KpKog-L9veg",  # 07 - Neural Networks Pt.5: ArgMax and SoftMax
    "https://www.youtube.com/watch?v=6ArSys5qHAU",  # 08 - Neural Networks Pt.6: Cross Entropy
    "https://www.youtube.com/watch?v=c7mL9d9_D0Q",  # 09 - Neural Networks Pt.7: Cross Entropy Derivatives
    "https://www.youtube.com/watch?v=HGwBXDKFk9I",  # 10 - Neural Networks Pt.8: CNNs
]

# ── Download Options ──────────────────────────────────────────────────────────
ydl_opts = {
    "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]",
    "outtmpl": os.path.join(OUTPUT_DIR, "%(playlist_index)02d_%(title)s.%(ext)s"),
    "merge_output_format": "mp4",
    "noplaylist": True,
}

# ── Download ──────────────────────────────────────────────────────────────────
print("Starting download of 10 StatQuest Deep Learning videos...\n")

for i, url in enumerate(VIDEO_URLS, start=1):
    print(f"[{i}/10] Downloading: {url}")
    try:
        # Set index manually since we're downloading one by one
        opts = dict(ydl_opts)
        opts["outtmpl"] = os.path.join(OUTPUT_DIR, f"{i:02d}_%(title)s.%(ext)s")
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
        print(f"  ✓ Done\n")
    except Exception as e:
        print(f"  ✗ Failed: {e}\n")

print("=" * 50)
print("All downloads complete!")
print(f"Videos saved in: {OUTPUT_DIR}/")
import os
import subprocess

VIDEOS_DIR = "videos"
AUDIOS_DIR = "audios"

os.makedirs(AUDIOS_DIR, exist_ok=True)

VIDEO_EXTENSIONS = (".mp4", ".webm", ".mkv", ".avi", ".mov")

video_files = sorted([
    f for f in os.listdir(VIDEOS_DIR)
    if f.lower().endswith(VIDEO_EXTENSIONS)
])

print(f"Found {len(video_files)} videos:")
for v in video_files:
    print(f"  {v}")

print("\nStarting conversion...\n")

for i, filename in enumerate(video_files, start=1):
    name_without_ext = os.path.splitext(filename)[0]
    output_filename  = name_without_ext + ".mp3"
    input_path       = os.path.join(VIDEOS_DIR, filename)
    output_path      = os.path.join(AUDIOS_DIR, output_filename)

    if os.path.exists(output_path):
        print(f"[{i}/{len(video_files)}] SKIP: {output_filename}")
        continue

    print(f"[{i}/{len(video_files)}] Converting: {filename}")
    result = subprocess.run(
        ["ffmpeg", "-i", input_path, "-vn",
         "-acodec", "libmp3lame", "-ar", "44100",
         "-ab", "192k", "-y", output_path],
        capture_output=True
    )

    if result.returncode != 0:
        print(f"  ✗ FAILED")
        print(result.stderr.decode())
    else:
        print(f"  ✓ Done → {output_filename}")

print("\n" + "="*50)
mp3s = sorted(os.listdir(AUDIOS_DIR))
print(f"Total MP3s: {len(mp3s)}")
for f in mp3s:
    print(f"  • {f}")
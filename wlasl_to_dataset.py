import json, os, cv2

WLASL_JSON = '/Users/ananya/Downloads/MinorProject/WLASL/start_kit/WLASL_v0.3.json'
VIDEO_DIR  = '/Users/ananya/Downloads/MinorProject/WLASL/start_kit/videos'
DATA_DIR   = '/Users/ananya/Downloads/MinorProject/data_words'
WORDS      = ['drink', 'computer', 'finish', 'now', 'wrong', 'all', 'deaf', 'no', 'yes', 'book']
MAX_FRAMES = 40

def extract_clip(video_path, frame_start, frame_end, out_dir):
    if os.path.exists(out_dir) and len(os.listdir(out_dir)) > 0:
        return len(os.listdir(out_dir))
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0
    if frame_end == -1:
        frame_end = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
    total = max(1, frame_end - frame_start)
    step  = max(1, total // MAX_FRAMES)
    saved = 0
    for i in range(frame_start, frame_end + 1, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imwrite(os.path.join(out_dir, f'frame_{saved:05d}.jpg'), frame)
        saved += 1
        if saved >= MAX_FRAMES:
            break
    cap.release()
    return saved

with open(WLASL_JSON) as f:
    data = json.load(f)

print(f"Loaded {len(data)} glosses from JSON")

for entry in data:
    gloss = entry['gloss'].lower()
    if gloss not in WORDS:
        continue

    # Find next available clip index for this word
    word_dir = os.path.join(DATA_DIR, gloss)
    os.makedirs(word_dir, exist_ok=True)
    existing = [d for d in os.listdir(word_dir) if os.path.isdir(os.path.join(word_dir, d))]
    clip_idx = len(existing)

    added = 0
    for inst in entry.get('instances', []):
        vid         = inst.get('video_id', '')
        frame_start = max(0, inst.get('frame_start', 1) - 1)
        frame_end   = inst.get('frame_end', -1)
        if frame_end != -1:
            frame_end -= 1
        video_path = os.path.join(VIDEO_DIR, vid + '.mp4')
        if not os.path.exists(video_path):
            continue
        out_dir = os.path.join(DATA_DIR, gloss, f'clip_{clip_idx:03d}')
        n = extract_clip(video_path, frame_start, frame_end, out_dir)
        if n > 0:
            print(f"  {gloss}/clip_{clip_idx:03d}: {n} frames saved")
            clip_idx += 1
            added += 1

    print(f"'{gloss}': {added} new clips added  (total clips: {clip_idx})")

print("\nDone! Run create_sequence_dataset.py next.")

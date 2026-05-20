import os
import pickle
import random
import time
import warnings
from collections import Counter

import cv2
import mediapipe as mp
import numpy as np

from feature_utils import extract_hand_features

warnings.filterwarnings("ignore")

# ── Try optional dependency ───────────────────────────────────────────────────
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# ══════════════════════════════════════════════════════════════════════════════
#  Configuration
# ══════════════════════════════════════════════════════════════════════════════
DATA_DIR        = './data'
OUTPUT_PATH     = 'data.pickle'

SEQ_LEN         = 20       # frames per sequence window
STEP            = 5        # stride between windows (overlap = SEQ_LEN - STEP)
MIN_CONFIDENCE  = 0.3      # MediaPipe detection threshold
LABEL_MODE      = 'letter' # 'letter' → folder name is a single letter (A-Z)
                           # 'word'   → folder name is the full word

# ── Augmentation ──────────────────────────────────────────────────────────────
AUGMENT         = True     # set False to disable all augmentation
AUGMENT_FACTOR  = 2        # extra augmented copies per original window
FLIP_PROB       = 0.5      # probability of horizontal flip per augmented copy
BRIGHTNESS_STD  = 0.05     # std-dev of Gaussian brightness noise (0 = off)
FEATURE_NOISE_STD = 0.008  # std-dev of Gaussian noise added to feature coords

# ── Train / validation split ──────────────────────────────────────────────────
VAL_SPLIT       = 0.15     # fraction held out for validation (0 = no split)
RANDOM_SEED     = 42
# ══════════════════════════════════════════════════════════════════════════════

mp_hands_module = mp.solutions.hands


# ─────────────────────────────────────────────────────────────────────────────
#  Feature extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_features_from_image(hands, img_path: str):
    """Return a 42-d feature vector or None if detection fails."""
    img = cv2.imread(img_path)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if not (results.multi_hand_landmarks and
            len(results.multi_hand_landmarks) == 1):
        return None

    feats = extract_hand_features(results.multi_hand_landmarks[0])
    if feats and len(feats) == 42:
        return np.array(feats, dtype=np.float32)
    return None


# ─────────────────────────────────────────────────────────────────────────────
#  Augmentation helpers
# ─────────────────────────────────────────────────────────────────────────────

def augment_sequence(window: np.ndarray) -> np.ndarray:
    """
    Apply random augmentation to a (SEQ_LEN, 42) feature window.
    Features are arranged as [x0,y0, x1,y1, ..., x20,y20] (21 landmarks × 2).
    """
    aug = window.copy()

    # Horizontal flip: mirror all x-coordinates around 0.5
    if random.random() < FLIP_PROB:
        # x values are at even indices (0, 2, 4, ...)
        aug[:, 0::2] = 1.0 - aug[:, 0::2]

    # Gaussian noise on feature coordinates
    if FEATURE_NOISE_STD > 0:
        aug += np.random.normal(0, FEATURE_NOISE_STD, aug.shape).astype(np.float32)
        aug = np.clip(aug, 0.0, 1.0)

    return aug


# ─────────────────────────────────────────────────────────────────────────────
#  Dataset building
# ─────────────────────────────────────────────────────────────────────────────

def build_dataset(hands) -> tuple[list, list, dict]:
    """
    Walk DATA_DIR, extract feature sequences, apply augmentation.
    Returns (sequences, labels, stats_dict).
    """
    sequences: list[np.ndarray] = []
    labels:    list[str]        = []
    stats:     dict             = {'skipped': [], 'per_class': {}}

    class_dirs = sorted([
        d for d in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, d))
    ])

    if not class_dirs:
        raise RuntimeError(f"No subdirectories found in DATA_DIR='{DATA_DIR}'.")

    iterator = tqdm(class_dirs, desc="Classes", unit="class") if HAS_TQDM else class_dirs

    for dir_name in iterator:
        dir_path = os.path.join(DATA_DIR, dir_name)
        label    = dir_name.strip().upper() if LABEL_MODE == 'letter' else dir_name.strip()

        if HAS_TQDM:
            iterator.set_postfix(label=label)

        # ── Collect per-frame features ────────────────────────────────────
        img_files = sorted([
            f for f in os.listdir(dir_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))
        ])

        frame_features: list[np.ndarray] = []
        for img_file in img_files:
            feats = extract_features_from_image(hands, os.path.join(dir_path, img_file))
            if feats is not None:
                frame_features.append(feats)

        detection_rate = len(frame_features) / max(len(img_files), 1) * 100

        if len(frame_features) < SEQ_LEN:
            reason = (
                f"only {len(frame_features)}/{len(img_files)} frames had valid "
                f"detections (need {SEQ_LEN})"
            )
            stats['skipped'].append((label, reason))
            print(f"  [SKIP] '{label}': {reason}")
            continue

        # ── Sliding window ────────────────────────────────────────────────
        n_orig = 0
        n_aug  = 0

        for start in range(0, len(frame_features) - SEQ_LEN + 1, STEP):
            window = np.stack(frame_features[start: start + SEQ_LEN])  # (SEQ_LEN, 42)

            # Original window
            sequences.append(window)
            labels.append(label)
            n_orig += 1

            # Augmented copies
            if AUGMENT:
                for _ in range(AUGMENT_FACTOR):
                    sequences.append(augment_sequence(window))
                    labels.append(label)
                    n_aug += 1

        total_for_class = n_orig + n_aug
        stats['per_class'][label] = {
            'images':     len(img_files),
            'valid':      len(frame_features),
            'det_rate':   detection_rate,
            'orig_seqs':  n_orig,
            'aug_seqs':   n_aug,
            'total_seqs': total_for_class,
        }

        aug_note = f"  +{n_aug} aug" if AUGMENT else ""
        print(
            f"  '{label}': {len(img_files)} imgs | "
            f"{len(frame_features)} valid ({detection_rate:.0f}%) | "
            f"{n_orig} seqs{aug_note} → {total_for_class} total"
        )

    return sequences, labels, stats


# ─────────────────────────────────────────────────────────────────────────────
#  Train / val split
# ─────────────────────────────────────────────────────────────────────────────

def split_dataset(sequences, labels, val_fraction, seed):
    """Stratified split: keeps class balance in both splits."""
    rng = random.Random(seed)

    class_indices: dict[str, list[int]] = {}
    for i, lbl in enumerate(labels):
        class_indices.setdefault(lbl, []).append(i)

    train_idx, val_idx = [], []
    for lbl, idxs in class_indices.items():
        shuffled = idxs[:]
        rng.shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * val_fraction))
        val_idx.extend(shuffled[:n_val])
        train_idx.extend(shuffled[n_val:])

    def gather(indices):
        seqs = [sequences[i] for i in indices]
        lbls = [labels[i]    for i in indices]
        return seqs, lbls

    return gather(train_idx), gather(val_idx)


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def save_pickle(path, sequences, labels):
    with open(path, 'wb') as f:
        pickle.dump({
            'data':       sequences,
            'labels':     labels,
            'seq_len':    SEQ_LEN,
            'n_features': 42,
        }, f)
    print(f"  Saved {len(sequences)} sequences → '{path}'")


def print_summary(stats, sequences, labels):
    print("\n" + "═" * 60)
    print("  DATASET SUMMARY")
    print("═" * 60)

    label_counts = Counter(labels)
    print(f"  {'Class':<20} {'Images':>7} {'Valid%':>7} {'Orig':>6} {'Aug':>6} {'Total':>7}")
    print("  " + "─" * 54)
    for lbl, info in stats['per_class'].items():
        print(
            f"  {lbl:<20} {info['images']:>7} "
            f"{info['det_rate']:>6.0f}% "
            f"{info['orig_seqs']:>6} "
            f"{info['aug_seqs']:>6} "
            f"{info['total_seqs']:>7}"
        )

    print("  " + "─" * 54)
    print(f"  {'TOTAL':<20} {'':>7} {'':>7} {'':>6} {'':>6} {len(sequences):>7}")

    if stats['skipped']:
        print(f"\n  Skipped {len(stats['skipped'])} class(es):")
        for lbl, reason in stats['skipped']:
            print(f"    • '{lbl}': {reason}")

    print("═" * 60 + "\n")


def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print(f"\nCreating dataset from '{DATA_DIR}'")
    print(f"  SEQ_LEN={SEQ_LEN}  STEP={STEP}  LABEL_MODE={LABEL_MODE}")
    print(f"  AUGMENT={AUGMENT}  AUGMENT_FACTOR={AUGMENT_FACTOR}  VAL_SPLIT={VAL_SPLIT}")
    print()

    t0 = time.time()

    try:
        hands = mp_hands_module.Hands(
            static_image_mode=True,
            min_detection_confidence=MIN_CONFIDENCE,
        )
    except RuntimeError as exc:
        raise RuntimeError(
            "MediaPipe could not start hand detection. On macOS this can happen "
            "from a headless or restricted terminal (needs an OpenGL context). "
            "Run this script from a normal local terminal/session."
        ) from exc

    try:
        sequences, labels, stats = build_dataset(hands)
    finally:
        hands.close()

    if not sequences:
        raise RuntimeError(
            "No valid sequences found. "
            "Check that DATA_DIR contains subdirectories with hand images."
        )

    print_summary(stats, sequences, labels)
    print(f"  Build time: {time.time() - t0:.1f}s")
    print()

    # ── Save full dataset ─────────────────────────────────────────────────
    save_pickle(OUTPUT_PATH, sequences, labels)

    # ── Optional train/val split ──────────────────────────────────────────
    if VAL_SPLIT > 0:
        (tr_seqs, tr_lbls), (val_seqs, val_lbls) = split_dataset(
            sequences, labels, VAL_SPLIT, RANDOM_SEED
        )
        save_pickle('train.pickle', tr_seqs, tr_lbls)
        save_pickle('val.pickle',   val_seqs, val_lbls)
        print(f"\n  Train: {len(tr_seqs)} sequences")
        print(f"  Val:   {len(val_seqs)} sequences")

    print("\nDone.\n")


if __name__ == '__main__':
    main()
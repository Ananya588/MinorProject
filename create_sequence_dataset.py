import os
import pickle

import cv2
import mediapipe as mp
import numpy as np

from feature_utils import (
    MULTI_HAND_FEATURE_SIZE,
    SEQUENCE_LENGTH,
    extract_multi_hand_features,
    normalize_sequence_length,
)

SEQUENCE_DATA_DIR = "./data_words"
OUTPUT_PATH = "data_words.pickle"
FEATURE_SIZE = MULTI_HAND_FEATURE_SIZE

mp_hands = mp.solutions.hands


def sorted_image_paths(sequence_dir):
    files = []
    for name in os.listdir(sequence_dir):
        path = os.path.join(sequence_dir, name)
        if os.path.isfile(path) and name.lower().endswith((".png", ".jpg", ".jpeg")):
            files.append(path)
    return sorted(files)


def load_sequence(hands, sequence_dir):
    frames = []
    for image_path in sorted_image_paths(sequence_dir):
        image = cv2.imread(image_path)
        if image is None:
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)
        if not results.multi_hand_landmarks:
            continue

        features = extract_multi_hand_features(
            results.multi_hand_landmarks,
            getattr(results, "multi_handedness", None),
        )
        if features is not None and len(features) == FEATURE_SIZE:
            frames.append(features)

    if not frames:
        return None

    return normalize_sequence_length(frames, SEQUENCE_LENGTH)


def main():
    data = []
    labels = []

    if not os.path.isdir(SEQUENCE_DATA_DIR):
        raise FileNotFoundError(
            f"Sequence data directory '{SEQUENCE_DATA_DIR}' was not found. "
            "Expected structure: data_words/<label>/<sequence_folder>/*.jpg"
        )

    hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.3)

    for label in sorted(os.listdir(SEQUENCE_DATA_DIR)):
        label_dir = os.path.join(SEQUENCE_DATA_DIR, label)
        if not os.path.isdir(label_dir):
            continue

        sequence_count = 0
        for sequence_name in sorted(os.listdir(label_dir)):
            sequence_dir = os.path.join(label_dir, sequence_name)
            if not os.path.isdir(sequence_dir):
                continue

            sequence = load_sequence(hands, sequence_dir)
            if sequence is not None:
                data.append(sequence)
                labels.append(label.strip().upper())
                sequence_count += 1

        print(f"  '{label}': {sequence_count} sequences")

    if not data:
        raise RuntimeError(
            "No valid sequences were found. Add frame folders under data_words/<label>/<sequence_folder>/."
        )

    with open(OUTPUT_PATH, "wb") as f:
        pickle.dump(
            {
                "data": np.asarray(data, dtype=np.float32),
                "labels": np.asarray(labels),
                "sequence_length": SEQUENCE_LENGTH,
                "feature_size": FEATURE_SIZE,
            },
            f,
        )

    hands.close()
    print(f"Saved {len(data)} sequences to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

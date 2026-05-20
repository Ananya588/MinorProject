import numpy as np

SEQUENCE_LENGTH = 20
SINGLE_HAND_FEATURE_SIZE = 42
MAX_SEQUENCE_HANDS = 2
MULTI_HAND_FEATURE_SIZE = SINGLE_HAND_FEATURE_SIZE * MAX_SEQUENCE_HANDS


def extract_hand_features(hand_landmarks):
    """Build translation and scale invariant features from 21 hand landmarks."""
    coords = np.array([(lm.x, lm.y) for lm in hand_landmarks.landmark], dtype=np.float32)
    if coords.shape != (21, 2):
        return None

    min_xy = coords.min(axis=0)
    max_xy = coords.max(axis=0)
    span = max_xy - min_xy
    scale = float(max(span.max(), 1e-6))

    normalized = (coords - min_xy) / scale
    return normalized.flatten().tolist()


def extract_multi_hand_features(multi_hand_landmarks, multi_handedness=None, max_hands=MAX_SEQUENCE_HANDS):
    """Build a fixed-size feature vector for up to two hands.

    Hands are ordered by handedness label when available so the same physical hand
    stays in the same feature slot across frames. Missing hands are zero-padded.
    """
    if not multi_hand_landmarks:
        return None

    hands = []
    for index, hand_landmarks in enumerate(multi_hand_landmarks[:max_hands]):
        features = extract_hand_features(hand_landmarks)
        if not features or len(features) != SINGLE_HAND_FEATURE_SIZE:
            continue

        handedness_label = None
        if multi_handedness and index < len(multi_handedness):
            classifications = getattr(multi_handedness[index], "classification", [])
            if classifications:
                handedness_label = str(classifications[0].label).upper()

        coords = np.array([(lm.x, lm.y) for lm in hand_landmarks.landmark], dtype=np.float32)
        mean_x = float(coords[:, 0].mean()) if coords.size else 0.5
        sort_key = 0 if handedness_label == "LEFT" else 1 if handedness_label == "RIGHT" else mean_x
        hands.append((handedness_label, sort_key, np.asarray(features, dtype=np.float32)))

    if not hands:
        return None

    hands.sort(key=lambda item: item[1])
    ordered_features = [item[2] for item in hands[:max_hands]]

    while len(ordered_features) < max_hands:
        ordered_features.append(np.zeros(SINGLE_HAND_FEATURE_SIZE, dtype=np.float32))

    return np.concatenate(ordered_features, axis=0).astype(np.float32)


def normalize_sequence_length(sequence, sequence_length=SEQUENCE_LENGTH):
    """Pad or trim a sequence of frame features to a fixed length."""
    if not sequence:
        return None

    sequence = [np.asarray(frame, dtype=np.float32) for frame in sequence]
    feature_size = sequence[0].shape[0]

    if len(sequence) >= sequence_length:
        trimmed = sequence[:sequence_length]
    else:
        pad = [np.zeros(feature_size, dtype=np.float32) for _ in range(sequence_length - len(sequence))]
        trimmed = sequence + pad

    return np.asarray(trimmed, dtype=np.float32)

import cv2
import numpy as np
import torch
import time
from collections import deque
import mediapipe as mp
import threading
import pyttsx3

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from feature_utils import extract_hand_features
from speech_to_text import SpeechToTextSession

# ── Text-to-Speech Setup (threaded, non-blocking) ────────────────────────────
def _speak_blocking(text):
    """Runs in a daemon thread so it never freezes the video feed."""
    engine = pyttsx3.init()
    engine.setProperty('rate', 160)
    engine.setProperty('volume', 1.0)
    engine.say(text)
    engine.runAndWait()

def speak(text):
    """Speak text in a background thread."""
    if text:
        threading.Thread(target=_speak_blocking, args=(text,), daemon=True).start()

# ── Load model ────────────────────────────────────────────────────────────────
CHECKPOINT_PATH = 'model.p'

from train_classifier import FingerspellLSTM

model = None
scaler = None
SEQ_LEN = None
CLASSES = None

# ── Inference settings ────────────────────────────────────────────────────────
PREDICT_EVERY   = 5      
CONFIDENCE_GATE = 0.65   
STABLE_FRAMES   = 8      
LETTER_RESET_TIMEOUT = 0.5
WORD_BREAK_TIMEOUT = 2.0
# ─────────────────────────────────────────────────────────────────────────────

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils


def load_checkpoint(path=CHECKPOINT_PATH):
    global model, scaler, SEQ_LEN, CLASSES

    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location='cpu')

    required = {'model_state', 'model_config', 'scaler', 'seq_len', 'classes'}
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(
            f"{path} is not a PyTorch fingerspelling checkpoint. "
            f"Missing keys: {sorted(missing)}. Run create_dataset.py, then train_classifier.py."
        )

    cfg = checkpoint['model_config']
    model = FingerspellLSTM(
        cfg['input_size'], cfg['hidden_size'],
        cfg['num_layers'], cfg['num_classes'], cfg['dropout']
    )
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    scaler  = checkpoint['scaler']
    SEQ_LEN = int(checkpoint['seq_len'])
    CLASSES = checkpoint['classes']
    return model, scaler, SEQ_LEN, CLASSES


def predict_from_buffer(buf):
    if model is None or scaler is None or SEQ_LEN is None:
        raise RuntimeError("Model is not loaded. Call load_checkpoint() first.")

    if len(buf) < SEQ_LEN:
        return None, 0.0
    seq = np.stack(list(buf))                                      # (SEQ_LEN, 42)
    seq = scaler.transform(seq)                                    # normalise
    x   = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)     # (1, T, 42)
    with torch.no_grad():
        logits = model(x)                                          # (1, num_classes)
        probs  = torch.softmax(logits, dim=1)
        conf, idx = probs.max(dim=1)
    return CLASSES[idx.item()], conf.item()


def render_ui(frame, pred, conf, sentence, pending, stable_count, stt_status, stt_text, stt_error):
    height, width = frame.shape[:2]

    # ── TOP BAR ──────────────────────────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (width, 50), (15, 15, 20), -1)
    cv2.putText(
        frame,
        "SIGN LANGUAGE INTERPRETER",
        (14, 32),
        cv2.FONT_HERSHEY_DUPLEX,
        0.7,
        (180, 220, 255),
        1,
        cv2.LINE_AA,
    )

    # Activity indicator (green dot when predicting)
    dot_color = (80, 220, 120) if pred else (80, 80, 100)
    cv2.circle(frame, (width - 20, 25), 8, dot_color, -1)

    # ── BOTTOM PANEL ─────────────────────────────────────────────────────────
    panel_y = height - 220
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, panel_y), (width, height), (12, 12, 18), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # ── LIVE PREDICTION BOX ──────────────────────────────────────────────────
    if pred:
        box_x, box_y = 14, panel_y + 10
        cv2.rectangle(frame, (box_x, box_y), (box_x + 180, box_y + 75), (30, 30, 40), -1)
        cv2.rectangle(frame, (box_x, box_y), (box_x + 180, box_y + 75), (60, 100, 160), 1)

        # Stability progress bar
        progress = min(stable_count / STABLE_FRAMES, 1.0)
        cv2.rectangle(
            frame,
            (box_x + 2, box_y + 65),
            (box_x + 2 + int(176 * progress), box_y + 72),
            (80, 180, 120),
            -1,
        )

        cv2.putText(frame, "LIVE", (box_x + 10, box_y + 18),
                    cv2.FONT_HERSHEY_DUPLEX, 0.45, (140, 170, 200), 1)

        cv2.putText(frame, pred, (box_x + 10, box_y + 50),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (220, 240, 255), 2)

        cv2.putText(frame, f"{int(conf * 100)}%",
                    (box_x + 110, box_y + 18),
                    cv2.FONT_HERSHEY_DUPLEX, 0.45, (140, 170, 200), 1)

    # ── CURRENT WORD ─────────────────────────────────────────────────────────
    current_text = pending if pending else "_"
    cv2.putText(frame, "CURRENT WORD",
                (220, panel_y + 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.45, (100, 130, 160), 1)

    cv2.putText(frame, current_text,
                (220, panel_y + 65),
                cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 220, 120), 2)

    # ── SENTENCE DISPLAY ─────────────────────────────────────────────────────
    sentence_text = " ".join(sentence)
    cv2.putText(frame, "SENTENCE",
                (14, panel_y + 105),
                cv2.FONT_HERSHEY_DUPLEX, 0.45, (100, 130, 160), 1)

    max_chars = max(12, width // 13)
    display_sentence = (
        sentence_text[-max_chars:] if len(sentence_text) > max_chars else sentence_text
    )

    cv2.putText(frame, display_sentence,
                (14, panel_y + 140),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (210, 210, 220), 1)

    # ── SPEECH-TO-TEXT DISPLAY ───────────────────────────────────────────────
    if stt_status in {"recording", "transcribing"}:
        speech_text = f"{stt_status.upper()}..."
        speech_color = (255, 220, 120)
    elif stt_status == "error":
        speech_text = f"ERROR: {stt_error}"
        speech_color = (90, 120, 255)
    else:
        speech_text = stt_text if stt_text else "_"
        speech_color = (210, 210, 220)

    speech_text = speech_text[-max_chars:] if len(speech_text) > max_chars else speech_text
    cv2.putText(frame, "SPEECH TEXT",
                (14, panel_y + 168),
                cv2.FONT_HERSHEY_DUPLEX, 0.45, (100, 130, 160), 1)
    cv2.putText(frame, speech_text,
                (130, panel_y + 168),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, speech_color, 1)

    # ── CONTROLS ─────────────────────────────────────────────────────────────
    cv2.putText(
        frame,
        "SPACE=commit word  BKSP=undo  V=speech-to-text  C=clear+speak  Q=quit",
        (14, height - 10),
        cv2.FONT_HERSHEY_DUPLEX,
        0.4,
        (90, 100, 120),
        1,
    )

    return frame


def main():
    load_checkpoint(CHECKPOINT_PATH)

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    frame_buffer       = deque(maxlen=SEQ_LEN)  # rolling feature window
    sentence           = []                      # committed words
    pending_word       = ''                      # word being spelled right now
    stable_count       = 0
    last_pred          = ''
    last_accepted_letter = ''
    last_hand_seen     = time.time()
    word_committed_after_pause = False
    frames_since_predict = 0
    stt = SpeechToTextSession(duration=5, language="en-IN")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    print("Sign language interpreter running. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        pred, conf = '', 0.0

        now = time.time()

        if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 1:
            last_hand_seen = now
            word_committed_after_pause = False
            lm = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

            feats = extract_hand_features(lm)
            if feats and len(feats) == 42:
                frame_buffer.append(np.array(feats, dtype=np.float32))

            frames_since_predict += 1
            if frames_since_predict >= PREDICT_EVERY:
                frames_since_predict = 0
                pred, conf = predict_from_buffer(frame_buffer)

                if pred and conf >= CONFIDENCE_GATE:
                    if pred == last_pred:
                        stable_count += 1
                    else:
                        stable_count = 1
                        last_pred    = pred

                    # ── Accept a stable letter, but keep building the word ──
                    if stable_count >= STABLE_FRAMES:
                        can_accept_letter = pred != last_accepted_letter
                        if can_accept_letter:
                            pending_word += pred
                            last_accepted_letter = pred
                            print(f"Accepted letter: {pred}  ->  current word: {pending_word}")

                        frame_buffer.clear()
                        stable_count = 0
                else:
                    stable_count = 0
        else:
            frame_buffer.clear()
            stable_count = 0
            last_pred = ''

            if now - last_hand_seen >= LETTER_RESET_TIMEOUT:
                last_accepted_letter = ''

            if (
                pending_word
                and not word_committed_after_pause
                and now - last_hand_seen >= WORD_BREAK_TIMEOUT
            ):
                sentence.append(pending_word)
                speak(pending_word)
                print(f"Word committed: {pending_word}  ->  sentence: {' '.join(sentence)}")
                pending_word = ''
                last_accepted_letter = ''
                word_committed_after_pause = True

        stt_status, stt_text, stt_error = stt.snapshot()
        frame = render_ui(
            frame,
            pred,
            conf,
            sentence,
            pending_word,
            stable_count,
            stt_status,
            stt_text,
            stt_error,
        )
        cv2.imshow('ASL Fingerspelling Interpreter', frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord(' '):
            # ── MANUAL COMMIT: add completed word to the sentence ────────────
            if pending_word:
                sentence.append(pending_word)
                speak(pending_word)
                print(f"Manual word commit: {pending_word}  ->  sentence: {' '.join(sentence)}")
                pending_word = ''
                stable_count = 0
                last_pred = ''
                last_accepted_letter = ''
                frame_buffer.clear()

        elif key == 8:                           # Backspace — undo last word
            if pending_word:
                pending_word = pending_word[:-1]
                last_accepted_letter = pending_word[-1] if pending_word else ''
            elif sentence:
                sentence.pop()

        elif key == ord('v'):
            started = stt.start()
            if started:
                print("Speech-to-text recording started.")

        elif key == ord('c'):
            # ── CLEAR: speak the full sentence first, then reset ─────────────
            if sentence:
                speak(' '.join(sentence))        #  speak full sentence before clearing
            sentence.clear()
            pending_word = ''
            stable_count = 0
            last_pred = ''
            last_accepted_letter = ''
            frame_buffer.clear()

    cap.release()
    hands.close()
    cv2.destroyAllWindows()
    print("Final sentence:", ' '.join(sentence))


if __name__ == '__main__':
    main()

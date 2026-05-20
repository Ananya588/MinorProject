import argparse
import pickle
import re
import subprocess
import sys
import threading
import time
import warnings
from collections import Counter, deque
from queue import Empty, Queue

import cv2
import mediapipe as mp
import numpy as np

from feature_utils import extract_multi_hand_features
from speech_to_text import SpeechToTextSession

warnings.filterwarnings("ignore")

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

try:
    import yt_dlp
except ImportError:
    yt_dlp = None

MODEL_PATH = "./model_words.p"
DEFAULT_INPUT_SOURCE = "0"
PREDICTION_WINDOW = 5
SEQUENCE_CONFIDENCE_THRESHOLD = 0.65
HOLD_PREDICTIONS_REQUIRED = 4
SAME_WORD_COOLDOWN = 1.5
WORD_BREAK_TIMEOUT = 2.0
SENTENCE_BREAK_TIMEOUT = 4.0
MAX_SENTENCE_WORDS = 20
FONT = cv2.FONT_HERSHEY_DUPLEX

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

prediction_buffer = deque(maxlen=PREDICTION_WINDOW)
stable_count = 0
last_accepted_word = None
last_accepted_time = 0.0
last_hand_seen = time.time()

current_word = None
word_history = []
sentence_done = False
sentence_spoken = False

MODEL = None
CLASSES = []
SEQUENCE_LENGTH = 0
FEATURE_SIZE = 0
FLATTENED = True
frame_buffer = deque()


def load_model():
    with open(MODEL_PATH, "rb") as f:
        model_dict = pickle.load(f)

    backend = model_dict.get("backend", "sklearn")
    if backend == "tensorflow":
        if tf is None:
            raise ImportError("TensorFlow is required to run the saved sequence model.")
        model = tf.keras.models.load_model(model_dict["model_path"])
        flattened = False
    else:
        model = model_dict["model"]
        flattened = bool(model_dict.get("flattened", True))

    classes = [str(label).strip().upper() for label in model_dict["classes"]]
    sequence_length = int(model_dict["sequence_length"])
    feature_size = int(model_dict["feature_size"])
    return model, classes, sequence_length, feature_size, flattened


def decode_sequence_prediction(raw_prediction):
    if isinstance(raw_prediction, np.generic):
        raw_prediction = raw_prediction.item()

    if isinstance(raw_prediction, bytes):
        raw_prediction = raw_prediction.decode("utf-8", errors="ignore")

    if isinstance(raw_prediction, str):
        cleaned = raw_prediction.strip().upper()
        if cleaned in CLASSES:
            return cleaned
        try:
            index = int(cleaned)
        except ValueError:
            return cleaned or "?"
        if 0 <= index < len(CLASSES):
            return CLASSES[index]
        return cleaned or "?"

    try:
        index = int(raw_prediction)
    except (TypeError, ValueError):
        cleaned = str(raw_prediction).strip().upper()
        return cleaned if cleaned in CLASSES else (cleaned or "?")

    if 0 <= index < len(CLASSES):
        return CLASSES[index]
    return str(raw_prediction).strip().upper() or "?"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run sign-language prediction from a webcam or a video file."
    )
    parser.add_argument(
        "--input",
        dest="input_source",
        default=DEFAULT_INPUT_SOURCE,
        help="Camera index like '0' or a video file path.",
    )
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="Disable horizontal mirroring of frames. Useful for prerecorded videos.",
    )
    return parser.parse_args()


def is_youtube_url(source):
    return bool(re.match(r"^https?://(www\.)?(youtube\.com|youtu\.be)/", source.strip(), re.IGNORECASE))


def resolve_video_source(input_source):
    source = input_source.strip()
    if not is_youtube_url(source):
        return source, source

    if yt_dlp is None:
        raise ImportError(
            "Opening YouTube links requires 'yt-dlp'. Install it with: pip install yt-dlp"
        )

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "best[ext=mp4]/best",
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(source, download=False)

    stream_url = info.get("url")
    title = info.get("title", source)
    if not stream_url:
        raise RuntimeError(f"Could not resolve stream URL for: {input_source}")

    return stream_url, title


def open_capture(input_source):
    source = input_source.strip()
    if source.isdigit():
        capture = cv2.VideoCapture(int(source))
        source_label = f"camera {source}"
    else:
        resolved_source, source_label = resolve_video_source(source)
        capture = cv2.VideoCapture(resolved_source)

    if not capture.isOpened():
        raise RuntimeError(f"Input source could not be opened: {input_source}")

    return capture, source_label


class SpeechEngine:
    def __init__(self):
        self.backend = "say" if sys.platform == "darwin" else "pyttsx3"
        self.enabled = self.backend == "say" or pyttsx3 is not None
        self.queue = Queue()
        self._stop = threading.Event()
        self._thread = None
        self.engine = None

        if not self.enabled:
            print("Speech disabled: install 'pyttsx3' to enable voice output.")
            return

        if self.backend == "pyttsx3":
            try:
                self.engine = pyttsx3.init()
                self.engine.setProperty("rate", 165)
            except Exception as exc:
                self.enabled = False
                self.engine = None
                print(f"Speech disabled: {exc}")
                return

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def say(self, text):
        if self.enabled and text:
            self.queue.put(("say", text))

    def say_priority(self, text):
        if self.enabled and text:
            self.clear_pending()
            self.queue.put(("priority", text))

    def clear_pending(self):
        if not self.enabled:
            return

        while True:
            try:
                self.queue.get_nowait()
            except Empty:
                break

    def _run(self):
        while not self._stop.is_set():
            try:
                item = self.queue.get(timeout=0.1)
            except Empty:
                continue

            if item is None:
                break

            mode, text = item

            try:
                if self.backend == "say":
                    subprocess.run(["say", text], check=False)
                elif mode == "priority":
                    self.engine.stop()
                    self.engine.say(text)
                    self.engine.runAndWait()
                else:
                    self.engine.say(text)
                    self.engine.runAndWait()
            except Exception as exc:
                print(f"Speech error: {exc}")

    def close(self):
        if not self.enabled:
            return

        self._stop.set()
        self.queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        try:
            self.engine.stop()
        except Exception:
            pass


def get_confidence(prediction_buf, label):
    if not prediction_buf:
        return 0.0
    return sum(1 for prediction in prediction_buf if prediction == label) / len(prediction_buf)


def build_sentence_text():
    words = word_history + ([current_word] if current_word else [])
    return " ".join(words)


def clear_active_prediction_state(clear_current_word=False):
    global stable_count, last_accepted_word, last_accepted_time, current_word

    prediction_buffer.clear()
    frame_buffer.clear()
    stable_count = 0
    last_accepted_word = None
    last_accepted_time = 0.0
    if clear_current_word:
        current_word = None


def commit_current_word(speaker, prefix, speak_word=True):
    global current_word, word_history

    if not current_word:
        return None

    completed = current_word
    word_history.append(completed)
    current_word = None
    clear_active_prediction_state()

    if speak_word:
        speaker.say(completed)

    print(f"  {prefix}: {completed}  ->  sentence: {' '.join(word_history)}")
    return completed


def speak_sentence(speaker):
    global sentence_spoken

    final = build_sentence_text().strip()
    if not final:
        return ""

    speaker.say_priority(final)
    sentence_spoken = True
    print(f"\n  FINAL SENTENCE: {final}\n")
    return final


def predict_word(sequence_array):
    model_input = sequence_array.reshape(1, -1) if FLATTENED else sequence_array[np.newaxis, ...]
    confidence = None

    if FLATTENED:
        raw_prediction = MODEL.predict(model_input)[0]
        predicted_word = decode_sequence_prediction(raw_prediction)
    else:
        probabilities = MODEL.predict(model_input, verbose=0)[0]
        predicted_word = CLASSES[int(np.argmax(probabilities))]
        confidence = float(np.max(probabilities))

    if hasattr(MODEL, "predict_proba"):
        probabilities = MODEL.predict_proba(model_input)[0]
        confidence = float(np.max(probabilities))

    return predicted_word, confidence


def render_ui(
    frame,
    predicted_word,
    confidence,
    stable_frac,
    sentence_done,
    last_hand_seen,
    stt_status,
    stt_text,
    stt_error,
):
    height, width = frame.shape[:2]
    now = time.time()

    cv2.rectangle(frame, (0, 0), (width, 54), (15, 15, 20), -1)
    cv2.putText(
        frame,
        "SIGN LANGUAGE INTERPRETER",
        (14, 34),
        FONT,
        0.65,
        (180, 220, 255),
        1,
        cv2.LINE_AA,
    )

    hand_active = (now - last_hand_seen) < 0.3
    dot_color = (80, 220, 120) if hand_active else (80, 80, 100)
    cv2.circle(frame, (width - 18, 26), 8, dot_color, -1)

    panel_y = height - 220
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, panel_y), (width, height), (12, 12, 18), -1)
    cv2.addWeighted(overlay, 0.84, frame, 0.16, 0, frame)

    if predicted_word and hand_active:
        box_x, box_y = 14, panel_y + 10
        cv2.rectangle(frame, (box_x, box_y), (box_x + 185, box_y + 76), (30, 30, 40), -1)
        cv2.rectangle(frame, (box_x, box_y), (box_x + 185, box_y + 76), (60, 100, 160), 1)
        progress_width = int(181 * stable_frac)
        cv2.rectangle(
            frame,
            (box_x + 2, box_y + 66),
            (box_x + 2 + progress_width, box_y + 73),
            (80, 180, 120),
            -1,
        )
        cv2.putText(frame, "LIVE", (box_x + 10, box_y + 18), FONT, 0.42, (140, 170, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, predicted_word, (box_x + 10, box_y + 50), FONT, 0.95, (220, 240, 255), 2, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"{int((confidence or 0.0) * 100)}%" if confidence is not None else "VOTE",
            (box_x + 118, box_y + 18),
            FONT,
            0.42,
            (140, 170, 200),
            1,
            cv2.LINE_AA,
        )

    current_text = current_word if current_word else "_"
    cv2.putText(frame, "CURRENT WORD", (220, panel_y + 28), FONT, 0.42, (100, 130, 160), 1, cv2.LINE_AA)
    cv2.putText(frame, current_text, (220, panel_y + 65), FONT, 1.15, (255, 220, 120), 2, cv2.LINE_AA)

    sentence = build_sentence_text()
    sentence_color = (80, 200, 120) if sentence_done else (100, 130, 160)
    sentence_label = "SENTENCE ✓" if sentence_done else "SENTENCE"
    cv2.putText(frame, sentence_label, (14, panel_y + 108), FONT, 0.42, sentence_color, 1, cv2.LINE_AA)

    max_chars = max(12, width // 13)
    display_sentence = sentence[-max_chars:] if len(sentence) > max_chars else sentence
    cv2.putText(frame, display_sentence, (14, panel_y + 142), FONT, 0.7, (210, 210, 220), 1, cv2.LINE_AA)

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
    cv2.putText(frame, "SPEECH TEXT", (14, panel_y + 168), FONT, 0.42, (100, 130, 160), 1, cv2.LINE_AA)
    cv2.putText(frame, speech_text, (130, panel_y + 168), FONT, 0.55, speech_color, 1, cv2.LINE_AA)

    buffer_status = f"SEQ {len(frame_buffer)}/{SEQUENCE_LENGTH}   VOTE {len(prediction_buffer)}/{PREDICTION_WINDOW}"
    cv2.putText(frame, buffer_status, (14, height - 30), FONT, 0.4, (120, 130, 145), 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        "SPACE: commit word   BACKSPACE: delete   V: speech-to-text   ENTER: speak/reset   ESC: quit",
        (14, height - 8),
        FONT,
        0.38,
        (70, 80, 90),
        1,
        cv2.LINE_AA,
    )

    elapsed_no_hand = now - last_hand_seen
    if 0.1 < elapsed_no_hand < WORD_BREAK_TIMEOUT:
        progress_width = int(width * (elapsed_no_hand / WORD_BREAK_TIMEOUT))
        cv2.rectangle(frame, (0, panel_y - 4), (progress_width, panel_y), (80, 140, 220), -1)

    return frame


def main():
    global stable_count, last_accepted_word, last_accepted_time
    global last_hand_seen, current_word, word_history, sentence_done, sentence_spoken
    global MODEL, CLASSES, SEQUENCE_LENGTH, FEATURE_SIZE, FLATTENED, frame_buffer

    args = parse_args()
    MODEL, CLASSES, SEQUENCE_LENGTH, FEATURE_SIZE, FLATTENED = load_model()
    frame_buffer = deque(maxlen=SEQUENCE_LENGTH)

    cap, source_label = open_capture(args.input_source)
    if args.input_source.strip().isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    speaker = SpeechEngine()
    stt = SpeechToTextSession(duration=5, language="en-IN")

    print("Sign Language Interpreter started.")
    print(f"  Input source: {source_label}")
    print(f"  Loaded classes: {', '.join(CLASSES)}")
    print("  Hold a sign steadily until the predicted word stabilizes.")
    print("  Lower your hand to commit the current word.")
    print("  Press SPACE to commit manually, ENTER to speak/reset, ESC to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if not args.no_flip:
            frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        now = time.time()

        predicted_word = None
        confidence = 0.0
        stable_frac = 0.0

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            last_hand_seen = now
            sentence_done = False
            sentence_spoken = False

            x_coords = []
            y_coords = []
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )
                for landmark in hand_landmarks.landmark:
                    x_coords.append(landmark.x)
                    y_coords.append(landmark.y)

            features = extract_multi_hand_features(
                results.multi_hand_landmarks,
                getattr(results, "multi_handedness", None),
            )
            if features is not None and len(features) == FEATURE_SIZE:
                frame_buffer.append(np.asarray(features, dtype=np.float32))

            if len(frame_buffer) == SEQUENCE_LENGTH:
                sequence_array = np.asarray(frame_buffer, dtype=np.float32)
                predicted_word, confidence = predict_word(sequence_array)

                confidence_ok = (
                    confidence >= SEQUENCE_CONFIDENCE_THRESHOLD
                    if confidence is not None
                    else True
                )

                if confidence_ok:
                    prediction_buffer.append(predicted_word)
                    voted_word = Counter(prediction_buffer).most_common(1)[0][0]
                    vote_confidence = get_confidence(prediction_buffer, voted_word)
                    predicted_word = voted_word

                    stable_vote = vote_confidence >= 0.7
                    if len(prediction_buffer) == PREDICTION_WINDOW and stable_vote:
                        stable_count += 1
                    else:
                        stable_count = 0

                    if confidence is None:
                        confidence = vote_confidence
                else:
                    prediction_buffer.clear()
                    stable_count = 0

                stable_frac = min(stable_count / HOLD_PREDICTIONS_REQUIRED, 1.0)

                if (
                    stable_count >= HOLD_PREDICTIONS_REQUIRED
                    and (
                        predicted_word != last_accepted_word
                        or now - last_accepted_time > SAME_WORD_COOLDOWN
                    )
                ):
                    current_word = predicted_word
                    last_accepted_word = predicted_word
                    last_accepted_time = now
                    stable_count = 0
                    prediction_buffer.clear()
                    print(f"  Accepted: {current_word}")

            x1 = max(0, int(min(x_coords) * width) - 15)
            y1 = max(0, int(min(y_coords) * height) - 15)
            x2 = min(width, int(max(x_coords) * width) + 15)
            y2 = min(height, int(max(y_coords) * height) + 15)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 120, 200), 2)

        else:
            elapsed = now - last_hand_seen
            prediction_buffer.clear()
            frame_buffer.clear()
            stable_count = 0

            if elapsed >= WORD_BREAK_TIMEOUT and current_word:
                commit_current_word(speaker, "Word committed")

            if elapsed >= SENTENCE_BREAK_TIMEOUT and word_history:
                sentence_done = True
                if not sentence_spoken:
                    speak_sentence(speaker)

        if len(word_history) > MAX_SENTENCE_WORDS:
            word_history = word_history[-MAX_SENTENCE_WORDS:]

        stt_status, stt_text, stt_error = stt.snapshot()
        frame = render_ui(
            frame,
            predicted_word,
            confidence,
            stable_frac,
            sentence_done,
            last_hand_seen,
            stt_status,
            stt_text,
            stt_error,
        )
        cv2.imshow("Sign Language Interpreter", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == 8:
            if current_word:
                removed = current_word
                current_word = None
                print(f"  Deleted current word: {removed}")
                clear_active_prediction_state()
            elif word_history:
                removed = word_history.pop()
                print(f"  Removed committed word: {removed}")
        elif key == 32:
            if current_word:
                commit_current_word(speaker, "Manual commit")
        elif key == ord("v"):
            if stt.start():
                print("Speech-to-text recording started.")
        elif key == 13:
            if current_word:
                commit_current_word(speaker, "Manual enter", speak_word=False)
            speak_sentence(speaker)
            word_history = []
            current_word = None
            sentence_done = False
            sentence_spoken = False
            clear_active_prediction_state()

    cap.release()
    hands.close()
    speaker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

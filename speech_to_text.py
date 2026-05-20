import argparse
import os
import tempfile
import threading
import wave

import numpy as np
import sounddevice as sd

try:
    import speech_recognition as sr
except ImportError:
    sr = None


DEFAULT_DURATION = 5
DEFAULT_SAMPLE_RATE = 16000


def parse_args():
    parser = argparse.ArgumentParser(
        description="Record speech from the microphone and convert it to text."
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION,
        help="Seconds of microphone audio to record.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help="Recording sample rate.",
    )
    parser.add_argument(
        "--language",
        default="en-IN",
        help="Recognition language code, for example en-IN, en-US, or hi-IN.",
    )
    parser.add_argument(
        "--save-audio",
        default=None,
        help="Optional path to save the recorded WAV file.",
    )
    return parser.parse_args()


def record_audio(duration, sample_rate):
    print(f"Recording for {duration:g} seconds. Speak now...")

    sd.default.device = 0  # Built-in mic

    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()

    print("Recording complete.")

    # Debug check
    print("Max amplitude:", np.max(audio))

    # Normalize + boost volume
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))  # normalize
    audio = audio * 0.9  # boost

    # Convert to int16
    return (audio * 32767).astype(np.int16)


def save_wav(path, audio, sample_rate):
    audio = np.asarray(audio, dtype=np.int16)
    with wave.open(path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio.tobytes())


def transcribe_wav(path, language):
    if sr is None:
        raise ImportError(
            "SpeechRecognition is not installed. Install it with: "
            "python3 -m pip install SpeechRecognition"
        )

    recognizer = sr.Recognizer()
    with sr.AudioFile(path) as source:
        audio_data = recognizer.record(source)

    try:
        return recognizer.recognize_google(audio_data, language=language)
    except sr.UnknownValueError:
        return ""
    except sr.RequestError as exc:
        raise RuntimeError(f"Speech recognition service failed: {exc}") from exc


def transcribe_microphone(duration=DEFAULT_DURATION, sample_rate=DEFAULT_SAMPLE_RATE, language="en-IN"):
    audio = record_audio(duration, sample_rate)
    temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wav_path = temp_file.name
    temp_file.close()
    save_wav(wav_path, audio, sample_rate)

    try:
        return transcribe_wav(wav_path, language)
    finally:
        try:
            os.remove(wav_path)
        except OSError:
            pass


class SpeechToTextSession:
    """Small background speech-to-text worker for the OpenCV UI loops."""

    def __init__(self, duration=DEFAULT_DURATION, sample_rate=DEFAULT_SAMPLE_RATE, language="en-IN"):
        self.duration = duration
        self.sample_rate = sample_rate
        self.language = language
        self.status = "idle"
        self.text = ""
        self.error = ""
        self._thread = None
        self._lock = threading.Lock()

    @property
    def is_busy(self):
        with self._lock:
            return self.status in {"recording", "transcribing"}

    def start(self):
        with self._lock:
            if self.status in {"recording", "transcribing"}:
                return False
            self.status = "recording"
            self.error = ""

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return True

    def _set_status(self, status, text=None, error=None):
        with self._lock:
            self.status = status
            if text is not None:
                self.text = text
            if error is not None:
                self.error = error

    def _run(self):
        try:
            audio = record_audio(self.duration, self.sample_rate)
            self._set_status("transcribing")

            temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            wav_path = temp_file.name
            temp_file.close()
            save_wav(wav_path, audio, self.sample_rate)

            try:
                text = transcribe_wav(wav_path, self.language)
            finally:
                try:
                    os.remove(wav_path)
                except OSError:
                    pass

            self._set_status("done", text=text or "[speech not recognized]")
        except Exception as exc:
            self._set_status("error", error=str(exc))

    def snapshot(self):
        with self._lock:
            return self.status, self.text, self.error


def main():
    args = parse_args()
    audio = record_audio(args.duration, args.sample_rate)

    if args.save_audio:
        wav_path = args.save_audio
        save_wav(wav_path, audio, args.sample_rate)
        remove_after = False
    else:
        temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        wav_path = temp_file.name
        temp_file.close()
        save_wav(wav_path, audio, args.sample_rate)
        remove_after = True

    try:
        text = transcribe_wav(wav_path, args.language)
    finally:
        if remove_after:
            os.remove(wav_path)

    if text:
        print(f"Text: {text}")
    else:
        print("Text: [speech not recognized]")


if __name__ == "__main__":
    main()

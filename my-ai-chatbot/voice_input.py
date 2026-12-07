"""voice_input.py — Record audio from the microphone and transcribe with faster-whisper.

Usage as a script:
    python voice_input.py --duration 5 --model small

Usage as a module:
    from voice_input import record_and_transcribe
    text = record_and_transcribe(duration=5)
"""

import argparse
import os
import tempfile
from functools import lru_cache

import numpy as np
import scipy.io.wavfile as wavfile
import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
DEFAULT_MODEL = "small"
DEFAULT_DURATION = 5
DEVICE = "cpu"
COMPUTE_TYPE = "int8"


@lru_cache(maxsize=2)
def _get_model(model_name: str) -> WhisperModel:
    """Load and cache a faster-whisper model on CPU."""
    return WhisperModel(model_name, device=DEVICE, compute_type=COMPUTE_TYPE)


def _segments_to_text(segments) -> str:
    """Join transcribed segments into a clean string."""
    return " ".join(segment.text.strip() for segment in segments if segment.text.strip())


def record(duration: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Record `duration` seconds of mono audio from the default microphone.

    Returns a 1D float32 NumPy array.
    """
    print(f" Recording for {duration} second(s)... speak now")
    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    print("  Recording complete.")
    return audio.squeeze()


def transcribe_array(
    audio: np.ndarray,
    model: str = DEFAULT_MODEL,
    sample_rate: int = SAMPLE_RATE,
    use_temp_file: bool = False,
) -> str:
    """Transcribe a float32 NumPy audio array.

    Passes a 1D float32 array directly to faster-whisper by default, or writes a
    temporary WAV file if `use_temp_file=True`.
    """
    whisper_model = _get_model(model)
    audio_1d = np.asarray(audio, dtype=np.float32).squeeze()

    if sample_rate != SAMPLE_RATE:
        target_len = int(round(len(audio_1d) * SAMPLE_RATE / sample_rate))
        if target_len > 0:
            x_old = np.linspace(0.0, 1.0, num=len(audio_1d), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            audio_1d = np.interp(x_new, x_old, audio_1d).astype(np.float32)

    if not use_temp_file:
        segments, _ = whisper_model.transcribe(audio_1d, beam_size=5)
        return _segments_to_text(segments)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_path = f.name
        clipped = np.clip(audio_1d, -1.0, 1.0)
        wavfile.write(tmp_path, SAMPLE_RATE, (clipped * 32767).astype(np.int16))
    try:
        segments, _ = whisper_model.transcribe(tmp_path, beam_size=5)
        return _segments_to_text(segments)
    finally:
        os.unlink(tmp_path)


def transcribe_file(path: str, model: str = DEFAULT_MODEL) -> str:
    """Transcribe an existing WAV/audio file."""
    whisper_model = _get_model(model)
    segments, _ = whisper_model.transcribe(path, beam_size=5)
    return _segments_to_text(segments)


def record_and_transcribe(
    duration: float = DEFAULT_DURATION,
    model: str = DEFAULT_MODEL,
) -> str:
    """Record from the microphone and return the transcript."""
    audio = record(duration)
    print(" Transcribing...")
    return transcribe_array(audio, model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record and transcribe speech.")
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION,
        help="Recording duration in seconds (default: 5)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="faster-whisper model size or repo to use (default: small)",
    )
    args = parser.parse_args()

    transcript = record_and_transcribe(args.duration, args.model)
    print(f"\n Transcript:\n{transcript}\n")
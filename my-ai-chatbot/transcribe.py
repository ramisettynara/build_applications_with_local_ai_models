from pathlib import Path
from faster_whisper import WhisperModel

AUDIO_FILE    = Path(__file__).with_name("recording.wav")
WHISPER_MODEL = "small"


def transcribe(audio_path: str | Path, model: str = WHISPER_MODEL) -> str:
    """Transcribe an audio file and return the text."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Audio file not found: {path}. Run python record.py first."
        )
    print(f"Transcribing with {model}...")
    whisper_model = WhisperModel(model, device="cpu", compute_type="int8")
    segments, _ = whisper_model.transcribe(str(path), beam_size=5)
    return " ".join(segment.text.strip() for segment in segments)


if __name__ == "__main__":
    text = transcribe(AUDIO_FILE)
    print(f"\nTranscript:\n{text}")
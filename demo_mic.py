"""
demo_mic.py
-----------
Interactive real-time microphone speech recognition demo.
Uses non-blocking queueing to eliminate hardware buffer overflows.
Press Ctrl+C to stop listening.
"""

import logging
from stt import SpeechToText

# Configure logging so library messages are visible
logging.basicConfig(level=logging.INFO, format="[%(name)s %(levelname)s] %(message)s")


def on_chunk_transcribed(text: str, result):
    """Callback triggered whenever a chunk contains transcribed speech."""
    print(f"\r[Live Mic ({result.language})] {text}", flush=True)


def main():
    print("=" * 60)
    print("      Live Microphone Speech Recognition Demo")
    print("=" * 60 + "\n")
    
    # Initialize model
    stt = SpeechToText(
        model_size="base",
        device="mps",
        compute_type="int8"
    )

    print("\nListening to default microphone...")
    print("Speak into your microphone. Transcriptions will appear below.")
    print("Press Ctrl+C to exit.\n")

    try:
        for _ in stt.stream_microphone(
            chunk_duration=3.0,
            callback=on_chunk_transcribed,
            energy_threshold=0.01,
        ):
            pass
    except KeyboardInterrupt:
        print("\n\nStream stopped by user. Goodbye!")


if __name__ == "__main__":
    main()

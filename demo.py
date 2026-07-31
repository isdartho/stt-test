"""
demo.py
-------
Demonstration of SpeechToText supporting Apple Silicon MPS (Metal Performance Shaders) GPU acceleration.
"""

import json
import logging
import numpy as np
from stt import SpeechToText
from generate_sample_audio import generate_test_wav

# Configure logging so library messages are visible
logging.basicConfig(level=logging.INFO, format="[%(name)s %(levelname)s] %(message)s")


def run_demo():
    print("=" * 65)
    print("   Speech-To-Text Demo with Mac Apple Silicon (MPS) Support")
    print("=" * 65 + "\n")

    # 1. Initialize engine with Apple Silicon MPS GPU target!
    # device='mps' automatically leverages Mac GPU via PyTorch MPS
    stt = SpeechToText(
        model_size="tiny",
        device="mps",        # Target Mac Apple Silicon GPU!
        backend="auto"
    )

    print("\n" + "-" * 65)
    print(" 1. Audio File Transcription (.wav) on Apple Silicon (MPS)")
    print("-" * 65)

    sample_wav = generate_test_wav("sample.wav", duration_sec=3.0)
    result = stt.transcribe_file(sample_wav, word_timestamps=True)

    print(f"\n> Target Device:     {stt.device.upper()}")
    print(f"> Backend Engine:    {stt.backend}")
    print(f"> Detected Language: {result.language}")
    print(f"> Audio Duration:    {result.duration:.2f}s")
    print(f"> Processing Time:   {result.transcription_time_sec:.3f}s")
    print(f"> Transcribed Text:  '{result.text}'")

    print("\n> JSON Metadata Output:")
    print(json.dumps(result.to_dict(), indent=2))

    print("\n" + "-" * 65)
    print(" 2. In-Memory NumPy Audio Array Transcription")
    print("-" * 65)

    sample_rate = 16000
    t = np.linspace(0, 2.0, sample_rate * 2, endpoint=False)
    numpy_audio = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    array_result = stt.transcribe_audio_data(numpy_audio, sampling_rate=sample_rate)
    print(f"> Array Duration:   {array_result.duration:.2f}s")
    print(f"> Result Text:      '{array_result.text}'")

    print("\n" + "-" * 65)
    print(" 3. Live Microphone Streaming")
    print("-" * 65)
    print("To test live microphone speech recognition with MPS acceleration, run:")
    print("  python demo_mic.py\n")


if __name__ == "__main__":
    run_demo()

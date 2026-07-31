"""
generate_sample_audio.py
------------------------
Utility script to generate sample WAV audio files for SpeechToText testing.
"""

import wave
import numpy as np


def generate_test_wav(
    filename: str = "sample.wav",
    duration_sec: float = 3.0,
    sample_rate: int = 16000
) -> str:
    """
    Generates a 16kHz mono 16-bit PCM WAV audio file.
    Uses a multi-tone sweep signal for reliable audio pipeline testing.
    """
    num_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)
    
    # Synthesize proper linear chirp signal (300Hz → 800Hz)
    f0, f1 = 300.0, 800.0
    phase = 2 * np.pi * (f0 * t + (f1 - f0) / (2 * duration_sec) * t ** 2)
    audio_signal = 0.5 * np.sin(phase)
    
    # Convert to 16-bit signed integer PCM
    pcm16 = (audio_signal * 32767).astype(np.int16)

    with wave.open(filename, "wb") as wav_file:
        wav_file.setnchannels(1)       # Mono
        wav_file.setsampwidth(2)      # 16-bit PCM (2 bytes)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())

    return filename


if __name__ == "__main__":
    out_file = generate_test_wav()
    print(f"Sample WAV generated successfully: {out_file}")

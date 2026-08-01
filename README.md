# 🎙️ Open-Weight Speech-To-Text (STT) Python Library

A production-ready, modular Python Speech-To-Text (STT) library built on open-weight Whisper models. Supporting **Mac Apple Silicon GPU (MPS)** acceleration via PyTorch and **high-performance CPU/CUDA** quantization via `faster-whisper` (CTranslate2).

---

## ✨ Features

- 🍏 **Apple Silicon (MPS) Acceleration**: Hardware-accelerated GPU inference on Mac M1/M2/M3/M4 chips via PyTorch Metal Performance Shaders.
- ⚡ **CTranslate2 Int8 CPU Acceleration**: Ultra-fast inference with low memory footprint on cross-platform CPUs.
- 📁 **File & Array Transcription**: Supports `.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg` files as well as in-memory 1D float32 NumPy audio arrays.
- 📊 **Rich Metadata Output**: Returns segment-level and word-level timestamps, language detection confidence, and structured JSON output.
- 🎙️ **Non-Blocking Live Microphone Streaming**: Asynchronous queue-based recording eliminates hardware audio buffer overflows.

---

## ⚙️ Installation

1. Create and activate a Python virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Or manually install: `pip install faster-whisper torch transformers sounddevice soundfile numpy`)*

---

## 🚀 Quick Start

### 1. Mac Apple Silicon GPU (MPS Acceleration)

```python
from stt import SpeechToText

# Initialize with Mac Apple Silicon MPS GPU target
stt = SpeechToText(
    model_size="base",
    device="mps",      # Target Apple Silicon GPU
    backend="auto"     # Automatically selects PyTorch Transformers backend
)

result = stt.transcribe_file("path/to/audio.wav")

print("Transcribed Text:", result.text)
print("Device:", stt.device.upper())
print("Processing Time:", result.transcription_time_sec, "seconds")
```

### 2. High-Performance CPU (int8 Quantization)

```python
from stt import SpeechToText
import json

stt = SpeechToText(
    model_size="base",
    device="cpu",
    backend="faster-whisper",
    compute_type="int8"
)

result = stt.transcribe_file("audio.wav", word_timestamps=True)

# Export complete metadata to JSON
print(json.dumps(result.to_dict(), indent=2))
```

### 3. In-Memory NumPy Audio Array Transcription

```python
import numpy as np
from stt import SpeechToText

stt = SpeechToText(model_size="base")

# 16kHz mono float32 PCM audio array
audio_array = np.zeros(16000 * 3, dtype=np.float32)

result = stt.transcribe_audio_data(audio_array, sampling_rate=16000)
print("Result Text:", result.text)
```

---

## 💻 Hardware & Backend Selection Guide

| Hardware Target | `device` Parameter | `backend` Parameter | Engine Used | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Mac Apple Silicon** | `"mps"` or `"auto"` | `"auto"` or `"transformers"` | PyTorch MPS | Hardware GPU acceleration on Apple M-series chips |
| **Mac / Cross-Platform CPU** | `"cpu"` | `"faster-whisper"` | CTranslate2 (`int8`) | Low RAM usage, ARM NEON vector optimized |
| **NVIDIA GPU** | `"cuda"` | `"faster-whisper"` | CTranslate2 (`float16`) | High throughput CUDA acceleration |

---

## 📊 Model Benchmarks & Selection

| Model Name | Parameters | RAM Required | Best Use Case |
| :--- | :--- | :--- | :--- |
| `tiny` | 39M | ~300 MB | Ultra-fast lightweight CPU transcription |
| `base` | 74M | ~500 MB | Recommended balance of speed and accuracy |
| `small` | 244M | ~1.0 GB | High accuracy multilingual transcription |
| `medium` | 769M | ~2.6 GB | Complex audio and domain-specific terminology |
| `distil-large-v3` | 756M | ~2.5 GB | Near-large accuracy with 6x faster speed |
| `large-v3` | 1550M | ~4.5 GB | Maximum accuracy state-of-the-art model |

---

## 🎙️ Live Microphone Streaming

Run the included real-time microphone speech recognition demo:

```bash
python demo_mic.py
```

### Stream Code Example
```python
from stt import SpeechToText

stt = SpeechToText(model_size="base", device="auto")

# 1. Continuous Streaming Mode (sliding window)
for result in stt.stream_microphone(chunk_duration=3.0):
    print("Transcribed:", result.text)

# 2. Push-To-Talk Mode
is_button_pressed = False  # Set to True when key/button is held down

for result in stt.stream_microphone(is_active_fn=lambda: is_button_pressed):
    print("Transcribed Utterance:", result.text)
```

---

## 🛠️ API Reference

### `SpeechToText(model_size="base", device="auto", backend="auto", compute_type="int8")`
- `model_size`: Whisper model name ('tiny', 'base', 'small', 'medium', 'large-v3').
- `device`: Target execution device ('auto', 'mps', 'cuda', 'cpu').
- `backend`: STT backend ('auto', 'transformers', 'faster-whisper').
- `compute_type`: Quantization type for CTranslate2 ('int8', 'float16', 'float32').

### Methods
- `transcribe_file(audio_path, language=None, word_timestamps=True)` -> `TranscriptionResult`
- `transcribe_audio_data(audio_data, sampling_rate=16000)` -> `TranscriptionResult`
- `stream_microphone(chunk_duration=3.0, callback=None, energy_threshold=0.01, is_active_fn=None)` -> `Generator[TranscriptionResult]`

---

## 🏃 Running Demos

- **Apple Silicon MPS GPU Demo**:
  ```bash
  python demo.py
  ```
- **Continuous Microphone Streaming Demo**:
  ```bash
  python demo_mic.py
  ```
- **Push-To-Talk Interactive Terminal Demo**:
  ```bash
  python demo_ptt.py
  ```

### `TranscriptionResult` Attributes
- `.text`: Full transcribed string.
- `.language`: Detected language ISO code (e.g. `'en'`).
- `.duration`: Total audio duration in seconds.
- `.transcription_time_sec`: Inference execution time in seconds.
- `.segments`: List of `SegmentData` containing timestamps, text, and word-level timings.
- `.to_dict()`: Converts result into a JSON-serializable dictionary.

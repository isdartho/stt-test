"""
stt.py
------
A flexible, high-performance Speech-To-Text (STT) library supporting open-weight Whisper models
with support for:
- Apple Silicon GPU acceleration via PyTorch MPS (Metal Performance Shaders)
- CTranslate2 fast CPU/CUDA inference via `faster-whisper`
- File transcription, in-memory NumPy arrays, rich metadata, and non-blocking live mic streaming.
"""

import time
import logging
from dataclasses import dataclass, field
from queue import Queue, Empty
from typing import List, Optional, Generator, Callable, Dict, Any
import numpy as np

# [Fix #11] Library logging best practice: default to NullHandler,
# let the application configure output handlers.
logger = logging.getLogger("STT")
logger.addHandler(logging.NullHandler())

# Optional Imports
try:
    import torch
except ImportError:
    torch = None

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None

try:
    from transformers import pipeline as hf_pipeline
except ImportError:
    hf_pipeline = None

try:
    import soundfile as sf
except ImportError:
    sf = None


@dataclass
class WordTiming:
    """Word-level timing and confidence metadata."""
    word: str
    start: float
    end: float
    probability: float


@dataclass
class SegmentData:
    """Transcribed text segment with timestamps and confidence scores."""
    id: int
    start: float
    end: float
    text: str
    avg_logprob: float
    no_speech_prob: float
    words: List[WordTiming] = field(default_factory=list)


@dataclass
class TranscriptionResult:
    """Container for full transcription output and metadata."""
    text: str
    language: str
    language_probability: float
    duration: float
    segments: List[SegmentData]
    transcription_time_sec: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert transcription result to a serializable dictionary."""
        return {
            "text": self.text,
            "language": self.language,
            "language_probability": round(self.language_probability, 4),
            "duration": round(self.duration, 2),
            "transcription_time_sec": round(self.transcription_time_sec, 3),
            "segments": [
                {
                    "id": seg.id,
                    "start": round(seg.start, 2),
                    "end": round(seg.end, 2),
                    "text": seg.text,
                    "avg_logprob": round(seg.avg_logprob, 4),
                    "no_speech_prob": round(seg.no_speech_prob, 4),
                    "words": [
                        {
                            "word": w.word,
                            "start": round(w.start, 2),
                            "end": round(w.end, 2),
                            "probability": round(w.probability, 4),
                        }
                        for w in seg.words
                    ],
                }
                for seg in self.segments
            ],
        }


class SpeechToText:
    """
    Speech-to-Text engine supporting Mac Apple Silicon MPS and CTranslate2 faster-whisper.

    Supported devices: 'auto', 'mps' (Apple Silicon), 'cuda' (NVIDIA GPU), 'cpu'
    Supported backends: 'auto', 'transformers' (PyTorch MPS/CUDA), 'faster-whisper'
    """

    def __init__(
        self,
        model_size: str = "base",
        device: str = "auto",
        backend: str = "auto",
        compute_type: str = "int8",
        download_root: Optional[str] = None,
        cpu_threads: int = 4,
    ):
        """
        Initialize the STT engine.

        :param model_size: Whisper model size ('tiny', 'base', 'small', 'medium', 'large-v3')
        :param device: Hardware device target ('auto', 'mps', 'cuda', 'cpu')
        :param backend: Engine backend ('auto', 'transformers', 'faster-whisper')
        :param compute_type: Quantization type for faster-whisper ('int8', 'float16', 'float32')
        :param download_root: Path where model files are cached
        :param cpu_threads: Number of CPU threads for inference
        """
        self.model_size = model_size
        self.device = self._resolve_device(device)
        self.backend = self._resolve_backend(backend, self.device)
        self.compute_type = compute_type

        logger.info(f"Initializing STT [model='{model_size}', device='{self.device}', backend='{self.backend}']...")

        if self.backend == "transformers":
            if hf_pipeline is None:
                raise ImportError("PyTorch & transformers are required for MPS/transformers backend. Install `pip install torch transformers`.")
            
            # [Fix #8] Warn when compute_type is explicitly set but has no effect
            if compute_type != "int8":
                logger.warning(f"compute_type='{compute_type}' has no effect with the 'transformers' backend (only used by faster-whisper).")
            
            model_id = f"openai/whisper-{model_size}" if not model_size.startswith("openai/") else model_size
            torch_dtype = torch.float16 if self.device in ["mps", "cuda"] else torch.float32
            
            logger.info(f"Loading Hugging Face Transformers pipeline '{model_id}' on '{self.device}'...")
            self.model = hf_pipeline(
                "automatic-speech-recognition",
                model=model_id,
                dtype=torch_dtype,
                device=self.device,
            )
        else:
            if WhisperModel is None:
                raise ImportError("faster-whisper is required for CTranslate2 backend. Install `pip install faster-whisper`.")
            
            fw_device = "cpu" if self.device == "mps" else self.device
            if self.device == "mps":
                logger.info("Note: faster-whisper uses Apple Silicon CPU ARM NEON vector instructions for device='mps'.")
            
            logger.info(f"Loading faster-whisper model '{model_size}' on '{fw_device}' ({compute_type})...")
            self.model = WhisperModel(
                model_size_or_path=model_size,
                device=fw_device,
                compute_type=compute_type,
                download_root=download_root,
                cpu_threads=cpu_threads,
            )

        logger.info("STT Engine initialized successfully.")

    def _resolve_device(self, requested_device: str) -> str:
        """Resolve requested device to available hardware ('mps', 'cuda', or 'cpu')."""
        req = requested_device.lower()
        if req == "auto":
            if torch and torch.backends.mps.is_available():
                return "mps"
            elif torch and torch.cuda.is_available():
                return "cuda"
            else:
                return "cpu"
        
        if req == "mps":
            if torch and torch.backends.mps.is_available():
                return "mps"
            else:
                logger.warning("MPS device requested but PyTorch MPS is not available. Falling back to CPU.")
                return "cpu"
        
        # [Fix #3] Validate CUDA availability just like MPS
        if req == "cuda":
            if torch and torch.cuda.is_available():
                return "cuda"
            else:
                logger.warning("CUDA device requested but no NVIDIA GPU detected. Falling back to CPU.")
                return "cpu"
        
        return req

    def _resolve_backend(self, requested_backend: str, resolved_device: str) -> str:
        """Resolve requested backend ('transformers' or 'faster-whisper')."""
        req = requested_backend.lower()
        if req == "auto":
            if resolved_device == "mps" and hf_pipeline is not None:
                return "transformers"
            elif WhisperModel is not None:
                return "faster-whisper"
            elif hf_pipeline is not None:
                return "transformers"
            else:
                raise RuntimeError("No STT backend available. Install `faster-whisper` or `transformers`.")
        return req

    def _parse_faster_whisper_output(
        self,
        segments_raw,
        info,
        start_time: float,
        word_timestamps: bool,
        fallback_audio_length: int = 0,
        fallback_sample_rate: float = 16000.0,
    ) -> TranscriptionResult:
        """
        [Fix #5] Shared helper to convert raw faster-whisper output into TranscriptionResult.
        Eliminates duplicated segment-parsing logic across transcribe_file and transcribe_audio_data.
        """
        segments: List[SegmentData] = []
        full_text_parts: List[str] = []

        for seg in segments_raw:
            words = []
            if word_timestamps and getattr(seg, "words", None):
                words = [
                    WordTiming(
                        word=w.word,
                        start=w.start,
                        end=w.end,
                        probability=w.probability,
                    )
                    for w in seg.words
                ]
            
            segments.append(
                SegmentData(
                    id=seg.id,
                    start=seg.start,
                    end=seg.end,
                    text=seg.text,
                    avg_logprob=seg.avg_logprob,
                    no_speech_prob=seg.no_speech_prob,
                    words=words,
                )
            )
            if seg.text.strip():
                full_text_parts.append(seg.text.strip())

        transcription_time = time.time() - start_time
        duration = getattr(info, "duration", 0.0)
        if duration == 0.0 and fallback_audio_length > 0:
            duration = fallback_audio_length / fallback_sample_rate

        return TranscriptionResult(
            text=" ".join(full_text_parts),
            language=getattr(info, "language", "unknown"),
            language_probability=getattr(info, "language_probability", 0.0),
            duration=duration,
            segments=segments,
            transcription_time_sec=transcription_time,
        )

    @staticmethod
    def _normalize_audio(audio_data: np.ndarray) -> np.ndarray:
        """
        [Fix #2] Normalize audio to float32 in [-1.0, 1.0] range.
        Handles any integer PCM bit depth (16-bit, 24-bit, 32-bit) by dividing
        by the actual max amplitude instead of assuming 16-bit.
        """
        if audio_data.ndim > 1:
            audio_data = audio_data.squeeze()

        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)

        max_val = np.max(np.abs(audio_data))
        if max_val > 1.0:
            audio_data = audio_data / max_val

        return audio_data

    def transcribe_file(
        self,
        audio_path: str,
        language: Optional[str] = None,
        beam_size: int = 5,
        word_timestamps: bool = True,
        vad_filter: bool = True,
        initial_prompt: Optional[str] = None,
    ) -> TranscriptionResult:
        """
        Transcribe an audio file from disk (.wav, .mp3, .flac, .m4a, etc.).
        """
        start_time = time.time()

        if self.backend == "transformers":
            # Read audio file using soundfile if available to avoid system ffmpeg dependency
            if sf is not None:
                try:
                    audio_data, sr = sf.read(audio_path, dtype="float32")
                    # [Fix #1] Inline the transcription here instead of delegating
                    # to transcribe_audio_data, so start_time includes file I/O.
                    audio_data = self._normalize_audio(audio_data)
                    out = self.model({"raw": audio_data, "sampling_rate": sr})
                    transcription_time = time.time() - start_time
                    full_text = out.get("text", "").strip()
                    duration = len(audio_data) / float(sr) if len(audio_data) > 0 else 0.0

                    return TranscriptionResult(
                        text=full_text,
                        language=language or "auto",
                        language_probability=1.0,
                        duration=duration,
                        segments=[SegmentData(id=1, start=0.0, end=duration, text=full_text, avg_logprob=0.0, no_speech_prob=0.0)],
                        transcription_time_sec=transcription_time,
                    )
                except Exception as e:
                    logger.debug(f"Soundfile read fallback to pipeline path: {e}")

            generate_kwargs = {}
            if language:
                generate_kwargs["language"] = language

            out = self.model(
                audio_path,
                return_timestamps="word" if word_timestamps else True,
                generate_kwargs=generate_kwargs,
            )
            
            full_text = out.get("text", "").strip()
            chunks = out.get("chunks", [])
            segments: List[SegmentData] = []
            
            for idx, chunk in enumerate(chunks):
                ts = chunk.get("timestamp", (0.0, 0.0))
                start_ts = ts[0] if ts and ts[0] is not None else 0.0
                end_ts = ts[1] if ts and len(ts) > 1 and ts[1] is not None else start_ts
                
                segments.append(
                    SegmentData(
                        id=idx + 1,
                        start=start_ts,
                        end=end_ts,
                        text=chunk.get("text", "").strip(),
                        avg_logprob=0.0,
                        no_speech_prob=0.0,
                    )
                )

            transcription_time = time.time() - start_time
            return TranscriptionResult(
                text=full_text,
                language=language or "auto",
                language_probability=1.0,
                duration=segments[-1].end if segments else 0.0,
                segments=segments,
                transcription_time_sec=transcription_time,
            )

        else:
            segments_raw, info = self.model.transcribe(
                audio_path,
                language=language,
                beam_size=beam_size,
                word_timestamps=word_timestamps,
                vad_filter=vad_filter,
                initial_prompt=initial_prompt,
            )
            # [Fix #5] Use shared helper instead of duplicated parsing
            return self._parse_faster_whisper_output(segments_raw, info, start_time, word_timestamps)

    def transcribe_audio_data(
        self,
        audio_data: np.ndarray,
        sampling_rate: int = 16000,
        language: Optional[str] = None,
        word_timestamps: bool = False,
        vad_filter: bool = True,
    ) -> TranscriptionResult:
        """
        Transcribe an in-memory 1D float32 NumPy audio array (PCM samples).
        """
        # [Fix #2] Use safe normalization that handles any PCM bit depth
        audio_data = self._normalize_audio(audio_data)

        if self.backend == "transformers":
            start_time = time.time()
            out = self.model({"raw": audio_data, "sampling_rate": sampling_rate})
            transcription_time = time.time() - start_time
            full_text = out.get("text", "").strip()
            duration = len(audio_data) / float(sampling_rate) if len(audio_data) > 0 else 0.0
            
            return TranscriptionResult(
                text=full_text,
                language=language or "auto",
                language_probability=1.0,
                duration=duration,
                segments=[SegmentData(id=1, start=0.0, end=duration, text=full_text, avg_logprob=0.0, no_speech_prob=0.0)],
                transcription_time_sec=transcription_time,
            )

        else:
            start_time = time.time()
            segments_raw, info = self.model.transcribe(
                audio_data,
                language=language,
                word_timestamps=word_timestamps,
                vad_filter=vad_filter,
            )
            # [Fix #5] Use shared helper instead of duplicated parsing
            return self._parse_faster_whisper_output(
                segments_raw, info, start_time, word_timestamps,
                fallback_audio_length=len(audio_data),
                fallback_sample_rate=float(sampling_rate),
            )

    def stream_microphone(
        self,
        sample_rate: int = 16000,
        chunk_duration: float = 3.0,
        language: Optional[str] = None,
        callback: Optional[Callable[[str, TranscriptionResult], None]] = None,
        energy_threshold: float = 0.01,
        is_active_fn: Optional[Callable[[], bool]] = None,
    ) -> Generator[TranscriptionResult, None, None]:
        """
        Stream live microphone audio asynchronously using a thread-safe Queue.

        :param sample_rate: Audio sampling rate in Hz (default 16000)
        :param chunk_duration: Window duration in seconds (for continuous streaming)
        :param language: Target language or None for auto-detect
        :param callback: Callback function triggered on new transcription
        :param energy_threshold: Minimum RMS audio volume threshold to skip silence
        :param is_active_fn: Optional function returning True while Push-To-Talk is active.
                             When provided, audio is recorded while active and transcribed upon release.
        :yields: TranscriptionResult for each transcribed audio chunk
        """
        try:
            import sounddevice as sd
        except ImportError:
            raise ImportError(
                "Microphone streaming requires `sounddevice`. Install via `pip install sounddevice`."
            )

        audio_queue: Queue = Queue()

        def audio_callback(indata, frames, time_info, status):
            if status.input_overflow:
                logger.warning("Audio input overflow detected in hardware driver.")
            audio_queue.put(indata.copy())

        mode_str = "Push-To-Talk" if is_active_fn is not None else f"{chunk_duration}s continuous window"
        logger.info(f"Starting live microphone stream on '{self.device}' [{mode_str} @ {sample_rate}Hz]...")
        
        block_size = int(sample_rate * 0.5)
        target_samples = int(sample_rate * chunk_duration)
        buffer_chunks: List[np.ndarray] = []
        buffer_len = 0
        was_active = False

        try:
            with sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                blocksize=block_size,
                callback=audio_callback,
            ):
                while True:
                    try:
                        block = audio_queue.get(timeout=0.2)
                        flat_block = block.flatten()

                        # Push-To-Talk Mode
                        if is_active_fn is not None:
                            is_currently_active = is_active_fn()

                            if is_currently_active:
                                buffer_chunks.append(flat_block)
                                buffer_len += len(flat_block)
                                was_active = True
                            elif was_active and buffer_len > 0:
                                # PTT button just released — transcribe full recorded utterance
                                audio_buffer = np.concatenate(buffer_chunks)
                                buffer_chunks = []
                                buffer_len = 0
                                was_active = False

                                rms_energy = np.sqrt(np.mean(audio_buffer ** 2))
                                if rms_energy >= energy_threshold:
                                    result = self.transcribe_audio_data(
                                        audio_buffer,
                                        sampling_rate=sample_rate,
                                        language=language,
                                        vad_filter=True,
                                    )
                                    if result.text.strip():
                                        if callback:
                                            callback(result.text, result)
                                        yield result
                            continue

                        # Default Continuous Streaming Mode
                        buffer_chunks.append(flat_block)
                        buffer_len += len(flat_block)

                        if buffer_len >= target_samples:
                            audio_buffer = np.concatenate(buffer_chunks)
                            chunk_to_process = audio_buffer[:target_samples]
                            leftover = audio_buffer[target_samples:]
                            buffer_chunks = [leftover] if len(leftover) > 0 else []
                            buffer_len = len(leftover)

                            rms_energy = np.sqrt(np.mean(chunk_to_process ** 2))
                            if rms_energy < energy_threshold:
                                continue

                            result = self.transcribe_audio_data(
                                chunk_to_process,
                                sampling_rate=sample_rate,
                                language=language,
                                vad_filter=True,
                            )

                            if result.text.strip():
                                if callback:
                                    callback(result.text, result)
                                yield result

                    except Empty:
                        # Handle case where user releases PTT button while queue is empty
                        if is_active_fn is not None and was_active and not is_active_fn() and buffer_len > 0:
                            audio_buffer = np.concatenate(buffer_chunks)
                            buffer_chunks = []
                            buffer_len = 0
                            was_active = False

                            rms_energy = np.sqrt(np.mean(audio_buffer ** 2))
                            if rms_energy >= energy_threshold:
                                result = self.transcribe_audio_data(
                                    audio_buffer,
                                    sampling_rate=sample_rate,
                                    language=language,
                                    vad_filter=True,
                                )
                                if result.text.strip():
                                    if callback:
                                        callback(result.text, result)
                                    yield result
                        continue
        except KeyboardInterrupt:
            logger.info("Microphone streaming stopped by user.")
        except Exception as e:
            logger.error(f"Live microphone capture error: {e}")
            raise

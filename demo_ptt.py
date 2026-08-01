"""
demo_ptt.py
-----------
Interactive Push-To-Talk (PTT) Speech Recognition Demo.

Usage:
  1. Run `python demo_ptt.py`
  2. Press ENTER to START recording your voice.
  3. Speak into your microphone.
  4. Press ENTER again to STOP recording and transcribe the speech.
  5. Press Ctrl+C to exit.
"""

import logging
import threading
from stt import SpeechToText

# Configure logging
logging.basicConfig(level=logging.INFO, format="[%(name)s %(levelname)s] %(message)s")


class PTTController:
    def __init__(self):
        self._is_talking = False

    def is_talking(self) -> bool:
        return self._is_talking

    def toggle(self) -> bool:
        self._is_talking = not self._is_talking
        return self._is_talking


def main():
    print("=" * 60)
    print("        Push-To-Talk (PTT) Speech Recognition Demo")
    print("=" * 60 + "\n")

    stt = SpeechToText(model_size="base", device="auto")
    controller = PTTController()

    print("\n------------------------------------------------------------")
    print("  Controls:")
    print("    Press [ENTER] -> Start Talking")
    print("    Press [ENTER] -> Stop Talking & Transcribe")
    print("    Press [Ctrl+C] -> Exit Demo")
    print("------------------------------------------------------------\n")

    def key_listener():
        while True:
            try:
                input()
                is_active = controller.toggle()
                if is_active:
                    print("🔴 [RECORDING...] Speak into microphone. Press [ENTER] to finish.", flush=True)
                else:
                    print("⏳ [PROCESSING...] Transcribing speech...\n", flush=True)
            except (EOFError, KeyboardInterrupt):
                break

    listener_thread = threading.Thread(target=key_listener, daemon=True)
    listener_thread.start()

    print("Ready! Press [ENTER] to start talking...\n")

    def on_transcribed(text: str, result):
        print(f"👉 Transcribed: \"{text}\"")
        print(f"   Language: {result.language} | Audio: {result.duration:.2f}s | Inference: {result.transcription_time_sec:.3f}s\n")
        print("Ready! Press [ENTER] to start talking...\n", flush=True)

    try:
        for _ in stt.stream_microphone(
            is_active_fn=controller.is_talking,
            callback=on_transcribed,
            energy_threshold=0.005,
        ):
            pass
    except KeyboardInterrupt:
        print("\nExiting Push-To-Talk demo. Goodbye!")


if __name__ == "__main__":
    main()

"""An open recognizer for score.py: asr_whisper.py [MODEL]. Needs `pip install faster-whisper`."""

import sys

from faster_whisper import WhisperModel

model = WhisperModel(sys.argv[1] if len(sys.argv) > 1 else "small.en", compute_type="int8")
for path in sys.stdin.read().splitlines():
    segments, _ = model.transcribe(path, language="en", beam_size=1, condition_on_previous_text=False)
    print(" ".join(s.text.strip() for s in segments).replace("\n", " "), flush=True)

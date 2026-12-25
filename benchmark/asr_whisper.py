"""An open recognizer for score.py: asr_whisper.py [MODEL]. Needs `pip install faster-whisper soundfile soxr`."""

import sys

import soundfile as sf
import soxr
from faster_whisper import WhisperModel

model = WhisperModel(sys.argv[1] if len(sys.argv) > 1 else "small.en", compute_type="int8")
for path in sys.stdin.read().splitlines():
    # Samples, not the path: faster-whisper 1.2.1 cannot open files with PyAV 19.
    x, rate = sf.read(path, dtype="float32")
    segments, _ = model.transcribe(soxr.resample(x, rate, 16000), language="en", beam_size=1, condition_on_previous_text=False)
    print(" ".join(s.text.strip() for s in segments).replace("\n", " "), flush=True)

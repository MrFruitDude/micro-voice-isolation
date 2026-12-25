"""Send a recording through Opus, as a browser would before a call reaches a server."""

import subprocess

import numpy as np
import soundfile as sf


def opus(source, out):
    """Encode and decode at 48 kHz, then 24 kHz. Same length and alignment as the source."""
    encoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(source), "-ar", "48000", "-ac", "1", "-c:a", "libopus", "-b:a", "48k",
         "-application", "voip", "-frame_duration", "20", "-f", "ogg", "-"], capture_output=True, check=True).stdout
    raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "ogg", "-i", "-", "-ar", "24000", "-ac", "1", "-f", "s16le", "-"],
                         input=encoded, capture_output=True, check=True).stdout
    n = round(sf.info(source).duration * 24000)
    y = np.frombuffer(raw, "<i2")
    sf.write(out, np.pad(y, (0, max(0, n - len(y))))[:n], 24000, subtype="PCM_16")

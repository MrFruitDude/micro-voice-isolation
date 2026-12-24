"""Pack a checkpoint for the Rust filter: export.py IN.pt OUT.nfw"""

import sys
from pathlib import Path

from net import load, pack

pack(load(sys.argv[1]), Path(sys.argv[2]))

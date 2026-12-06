#!/usr/bin/env python3
"""Run m3_controls.py against the public aggregated phase_rich table."""
import os
import sys

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(OUT, "..", ".."))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import m3_controls as controls
from load_aggregated import load_aggregated

controls.build_rows = lambda _data, exclude: load_aggregated("rich", exclude=exclude)
controls.FIG = OUT
controls.main()

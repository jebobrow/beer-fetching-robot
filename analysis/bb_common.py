"""Shared helpers for the beer-balancer paper analysis.

Usage: every script takes the simulator folder (iLQR_CAD) as its first
argument and writes JSON/NPZ results into the folder given as the second.
Nothing in the simulator is modified.
"""

from __future__ import annotations

import os
import sys


def setup(sim_dir: str) -> None:
    sim_dir = os.path.abspath(sim_dir)
    if sim_dir not in sys.path:
        sys.path.insert(0, sim_dir)
    os.chdir(sim_dir)

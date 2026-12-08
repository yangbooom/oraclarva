"""Run-to-run determinism for simulation tools.

Found 2026-12-08 (docs/L1_MUJOCO_BODY_V1.md, step 36 follow-ups): the same
seed and settings gave different chemotaxis runs in fresh processes, and
identical runs once PYTHONHASHSEED was fixed. Somewhere in the simulation
path, iteration order over a set of strings (randomized per interpreter by
Python's hash seed) reaches the dynamics. Until that site is found, tools
pin the hash seed: ``pin_hash_seed()`` re-executes the interpreter with
PYTHONHASHSEED=0 if it is not already set to 0. Worker processes started by
ProcessPoolExecutor (spawn) inherit the environment, so they are pinned too.
"""
from __future__ import annotations

import os
import sys

HASH_SEED = "0"


def pin_hash_seed() -> None:
    """Re-exec this interpreter with PYTHONHASHSEED=0 unless already pinned."""
    if os.environ.get("PYTHONHASHSEED") == HASH_SEED:
        return
    os.environ["PYTHONHASHSEED"] = HASH_SEED
    os.execv(sys.executable, [sys.executable, *sys.argv])

"""Prepare saved indexed control/paired trajectories for the opt-in debug comparison."""
from pathlib import Path
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"data/local/l1em_public_connectome/runs/control/mujoco_v1/indexed_memory98/intact"
OUTPUT = ROOT/"data/local/indexed-playback-assets/indexed98.bin"
TRIALS = (
    ("learning_off", "A+", "be6f8e88001ca7d376bfe4a404d51ee63e3f1f0113ab1625ae8d37988ba997b8"),
    ("paired", "A+", "b3f6639afa5c8b45ee890ce872f6658940416cbd5732c5e5d1cce9df06e7c6c2"),
    ("paired", "B+", "59d7699452527214e25be39436923b5c6851f03369f7c6319112a62a225ed0ae"),
)


def encode():
    output = bytearray()
    for condition, group, expected in TRIALS:
        with np.load(SOURCE/condition/"seed0"/f"{group}A_-1.npz") as f:
            trace = f["trace"]
        if trace.shape != (20000,46) or hashlib.sha256(trace.tobytes()).hexdigest() != expected:
            raise ValueError("Unexpected stored indexed probe")
        pose = trace[19::20,:39].reshape(1000,13,3)[:,:,:2]*1e6
        counts = trace[:,39:].cumsum(axis=0)[19::20]
        output.extend(np.column_stack([pose.reshape(1000,26), counts]).astype("<f4").tobytes())
    return bytes(output)


if __name__ == "__main__":
    blob = encode()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(blob)
    print(OUTPUT, len(blob), hashlib.sha256(blob).hexdigest())

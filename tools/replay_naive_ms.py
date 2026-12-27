"""Record and verify the frozen, common-path neural replay with two processes."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


from replay_naive_path import DEST as SOURCE, run

DEST = SOURCE.parent / "naive_ms98"


def record(seed):
    subprocess.run([sys.executable, __file__, str(seed)], check=True)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0")
    if len(sys.argv) == 2:
        run(int(sys.argv[1]), record_dir=DEST)
    else:
        DEST.mkdir(exist_ok=True)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(record, range(6)))

"""Check the host-only specialization's build guards and model contract without stepping."""
from pathlib import Path
import subprocess
import tempfile

from export_research_bundle import ROOT, verify


def main():
    import mujoco
    home = Path(mujoco.__file__).parent
    lib = next(iter([*home.glob("libmujoco.*dylib"), *home.glob("libmujoco.so*")]))
    folder = ROOT / "data/local/research98/seed0"
    spec = verify(folder)
    if spec["seed"] != 0:
        raise ValueError("Expected seed 0")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if lib.suffix == ".dylib":
            framework = root / "mujoco.framework/Versions/A"
            framework.mkdir(parents=True)
            (framework / lib.name).symlink_to(lib)
        args = ["c++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                "-ffp-contract=off", "-I", ROOT/"native", "-I", home/"include"]
        for name in ("research_implicit.hpp", "research_two_site.hpp"):
            probe = subprocess.run([*args, "-D__ANDROID__", "-fsyntax-only", "-x", "c++", "-"],
                                   input=f'#include "{name}"\n', capture_output=True, text=True)
            if not probe.returncode or "require explicit debug specialization" not in probe.stderr:
                raise ValueError(f"Missing Android exclusion for {name}")
        exe = root / "preflight"
        subprocess.run([*args, ROOT/"tools/check_implicit_preflight.cpp", lib,
                        f"-Wl,-rpath,{root}", f"-Wl,-rpath,{home}", "-o", exe], check=True)
        subprocess.run([exe, folder/"body.xml"], check=True)
    if verify(folder) != spec:
        raise ValueError("Original bundle changed")


if __name__ == "__main__":
    main()

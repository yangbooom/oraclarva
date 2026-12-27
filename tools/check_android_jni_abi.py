"""Verify compiled Kotlin/Java declarations against both all-options host Debug libraries."""
import ctypes
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys


def verify(build, jdk, kotlin, root, debug_sources):
    package = "org.oraclarva.mobile"
    public = subprocess.check_output([jdk/"javap", "-public", "-classpath", kotlin,
                                      package+".NativeBridge"], text=True)
    signatures = []
    for line in public.splitlines():
        if " native " not in line:
            continue
        head, params = line.strip().split("(", 1)
        args = [f"{t} arg{i}" for i, t in enumerate(params[:-2].split(", ")) if t]
        signatures.append(head+"("+", ".join(args)+");")
    if not signatures:
        raise ValueError("No compiled Kotlin native declarations")
    # javac -h accepts Java source, so mirror only the compiled Kotlin method types.
    mirror = root/"NativeBridge.java"
    mirror.write_text("package "+package+"; public class NativeBridge {\n"+"\n".join(signatures)+"\n}")
    headers = root/"headers"
    headers.mkdir()
    subprocess.run([jdk/"javac", "-h", headers, "-d", headers, mirror,
                    *sorted(debug_sources.glob("*.java"))], check=True)
    ext = "dylib" if sys.platform == "darwin" else "so"
    libraries = [ctypes.CDLL(str(build/f"liboraclarva_{name}.{ext}")) for name in ("android","indexed")]
    counts = {}
    flags = []
    units = json.loads((build/"compile_commands.json").read_text())
    square = any(Path(unit["file"]).name=="square_bridge.cpp" for unit in units)
    live = any(Path(unit["file"]).name=="square_live_bridge.cpp" for unit in units)
    optional = {"SquareProbe":square, "SquareLive":live}
    for header in sorted(headers.glob("*.h")):
        flags.extend(["-include", header])
        owner = header.stem.split("_")[-1]
        symbols = re.findall(r"JNICALL (Java_\w+)", header.read_text())
        for symbol in symbols:
            actual = [hasattr(lib, symbol) for lib in libraries]
            indexed = owner=="IndexedProbe" or owner in optional
            expected = [not indexed, indexed and optional.get(owner,True)]
            if actual != expected:
                raise ValueError(f"Wrong library or missing export: {symbol}")
        if optional.get(owner,True):
            counts[owner] = len(symbols)
    if counts.get("NativeBridge") != len(signatures):
        raise ValueError("Incomplete compiled Kotlin ABI")
    checked = set()
    for unit in units:
        source = Path(unit["file"])
        if source.name not in {"android_bridge.cpp","research_bridge.cpp","matched_bridge.cpp","indexed_bridge.cpp","square_bridge.cpp","square_live_bridge.cpp"}:
            continue
        args = shlex.split(unit["command"])
        subprocess.run([*args[:args.index("-o")], "-fsyntax-only", *flags, source],
                       cwd=unit["directory"], check=True)
        checked.add(source.name)
    if len(checked) != 4+int(square)+int(live):
        raise ValueError("Missing Debug bridge")
    return counts

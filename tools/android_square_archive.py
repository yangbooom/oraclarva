"""Local-only, deterministic experimental assets. No Android installation or extraction."""
import hashlib
import json
from pathlib import PurePosixPath
from zipfile import ZIP_STORED, ZipFile, ZipInfo


def manifest(inputs, protocol):
    hashes = {}
    for name, source in sorted(inputs.items()):
        path = PurePosixPath(name)
        if (not path.parts or path.is_absolute() or ".." in path.parts or str(path)!=name
                or "\\" in name or name=="manifest.json" or source.is_symlink() or not source.is_file()):
            raise ValueError(f"invalid experimental input {name}")
        hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    record = dict(schema="square98-v1", status="experimental", protocol=protocol, files=hashes)
    return (json.dumps(record, sort_keys=True, separators=(",",":"), allow_nan=False)+"\n").encode()


def package(destination, inputs, protocol):
    raw = manifest(inputs, protocol)
    with ZipFile(destination, "x", compression=ZIP_STORED) as z:
        for name in ["manifest.json", *sorted(inputs)]:
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100600 << 16
            z.writestr(entry, raw if name=="manifest.json" else inputs[name].read_bytes())


def verify(path, inputs, protocol):
    # Recompute the allowed members and metadata from trusted local sources.
    raw = manifest(inputs, protocol)
    with ZipFile(path) as z:
        if z.namelist()!=["manifest.json", *sorted(inputs)]:
            raise ValueError("unexpected, missing, duplicate or reordered members")
        for entry in z.infolist():
            name = entry.filename
            expected = raw if name=="manifest.json" else inputs[name].read_bytes()
            if (entry.compress_type!=ZIP_STORED or entry.external_attr!=0o100600<<16
                    or entry.file_size!=len(expected) or z.read(entry)!=expected):
                raise ValueError(f"mismatch in {name}")
    return hashlib.sha256(raw).hexdigest()

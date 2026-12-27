"""Offline Android retention capture validation. No device or simulation."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from check_android_retention import verify, STAGES


@pytest.fixture
def capture(tmp_path):
    retention = tmp_path/"matched_retention98"
    training = tmp_path/"matched_training98"
    retention.mkdir()
    training.mkdir()
    digest = hashlib.sha256(b"training").hexdigest()
    (training/"3-2-A+.olb").write_bytes(b"training")
    (training/"3.json").write_text(json.dumps([dict(seed=3, slot=2, group="A+", graph=digest)]))
    matrices = {name: np.arange(222*48, dtype="<f8").reshape(222,48)+i
                for i, name in enumerate(sorted(STAGES))}
    np.savez(retention/"3-BA-A+.npz", graph=digest, **matrices)
    return dict(matched="retention-BA", order="BA", group="A+", seed=3,
                stage_sha256={k: hashlib.sha256(v.tobytes()).hexdigest() for k,v in matrices.items()})


def run(root, data):
    return verify("INSTRUMENTATION_RESULT: research="+data+"\r\nINSTRUMENTATION_CODE: -1\r\n",
                  3, "BA", "A+", root)


def test_all_stages_and_mismatch(tmp_path, capture):
    report = run(tmp_path, json.dumps(capture))
    assert report["exact"] and len(report["stages"]) == 12
    capture["stage_sha256"]["rest_no_sugar"] = "a"*64
    report = run(tmp_path, json.dumps(capture))
    assert not report["exact"] and report["mismatches"] == ["rest_no_sugar"]


def test_reject_ambiguous_or_incomplete_capture(tmp_path, capture):
    data = json.dumps(capture)
    for altered in [data.replace('"seed": 3', '"seed": 3, "seed": 3'),
                    data.replace('"seed": 3', '"seed": 3.0'),
                    data.replace('"BA"', '"AB"'), data.replace("A+", "B+"),
                    data.replace("retention-BA", "retention-AB"),
                    data+"\nINSTRUMENTATION_RESULT: research="+data,
                    data+"\nINSTRUMENTATION_CODE: 0", data+"\nINSTRUMENTATION_RESULT: error=failed"]:
        with pytest.raises(ValueError):
            run(tmp_path, altered)
    capture["stage_sha256"]["AB"] = "broken"
    with pytest.raises(ValueError):
        run(tmp_path, json.dumps(capture))
    del capture["stage_sha256"]["AB"]
    with pytest.raises(ValueError):
        run(tmp_path, json.dumps(capture))


def test_reject_wrong_reference_graph(tmp_path, capture):
    (tmp_path/"matched_training98/3-2-A+.olb").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="graph"):
        run(tmp_path, json.dumps(capture))

"""Synthetic result validation only. No JNI trial or model load."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from check_indexed_jni_host import verify_output


def test_indexed_four_way_output():
    expected = {k: f"{i:064x}/{i+4:064x}" for i,k in enumerate(("A/-1","A/1","B/-1","B/1"))}
    rows = [f"{key} {value}" for key,value in expected.items()]
    assert verify_output("\n".join(rows), expected)
    for invalid in [rows[:-1], rows+[rows[0]], rows[::-1], [rows[0],*rows[:-1]],
                    [rows[0].replace(" 0", " f"),*rows[1:]], [*rows[:-1],rows[-1][:-1]+"f"]]:
        with pytest.raises(ValueError):
            verify_output("\n".join(invalid), expected)


def test_paired_inputs_and_traces_reject_mislabeled_or_changed_output():
    from check_indexed_jni_host import verify_paired
    expected = {f"{group}/{odor}/{sign}": f"graph{group}/channels{odor}/trace{sign}"
                for group in ("A+","B+") for odor in ("A","B") for sign in (-1,1)}
    rows = [f"{key} {value}" for key,value in expected.items()]
    text = "\n".join(rows)
    assert verify_paired(text, expected)
    for bad in [rows[:-1], rows+[rows[0]], rows[::-1], [rows[0],*rows[:-1]]]:
        with pytest.raises(ValueError):
            verify_paired("\n".join(bad), expected)
    for field in ("A+/A/-1", "graphA+", "channelsA", "trace-1"):
        with pytest.raises(ValueError):
            verify_paired(text.replace(field,"wrong",1), expected)


def test_device_paired_is_not_off_or_wrong_group():
    import json
    from check_android_indexed import validate_device
    sample = dict(indexed_paired="g/c/t",group="A+",odor="B",sign=-1)
    def report(row):
        return "INSTRUMENTATION_RESULT: research="+json.dumps(row)+"\nINSTRUMENTATION_CODE: -1\n"
    validate_device(report(sample),"g/c/t","B",-1,"A+")
    for change in (dict(group="B+"),dict(odor="A"),dict(sign=1),dict(indexed_paired="wrong")):
        with pytest.raises(ValueError):
            validate_device(report(sample|change),"g/c/t","B",-1,"A+")
    off = report(dict(indexed_off="c/t",odor="B",sign=-1))
    validate_device(off,"c/t","B",-1,None)
    for invalid in (off, report(sample)*2, report(sample)+"INSTRUMENTATION_RESULT: error=x\n",
                    report(sample).replace('"sign": -1', '"sign": 1, "sign": -1'),
                    report(sample|dict(sign=-1.0)), report(sample).replace("-1\n","0\n")):
        with pytest.raises(ValueError):
            validate_device(invalid,"g/c/t","B",-1,"A+")

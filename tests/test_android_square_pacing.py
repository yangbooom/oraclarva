import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from square_pacing import analyze, ROW


def samples():
    base = np.zeros((11000,71))
    base[:,1] = np.arange(1,11001)
    base[:,2] = base[:,1]*.001
    ticks = np.r_[0,1,np.arange(11,11000,10),11000]
    rows = np.zeros(len(ticks),dtype=ROW)
    rows["slot"] = np.arange(len(rows))
    rows["start"] = rows["slot"]*10**9//60
    rows["elapsed"] = 9000000
    rows["frame"][1:] = base[ticks[1:]-1]
    rows["frame"][0,17:19] = .5
    return rows,base


def test_every_nonzero_display_tick_is_checked():
    rows,base=samples()
    result=analyze(rows,base)
    assert result["ticks"]==11000 and result["matched"]==len(rows)-1
    assert result["missed_slots"]==0 and result["batch_p50_p95"]==[10.,10.]
    for col in (1,10,21,30,69,70):
        bad=rows.copy()
        bad["frame"][50,col]+=1
        with pytest.raises(ValueError):
            analyze(bad,base)


def test_reject_incomplete_overlapping_and_oversized_batches():
    rows,base=samples()
    for bad in (rows[:-1],rows[1:],np.delete(rows,np.arange(10,16))):
        with pytest.raises(ValueError):
            analyze(bad,base)
    rows["elapsed"][10]=20000000
    with pytest.raises(ValueError):
        analyze(rows,base)


def test_slot_wait_and_lateness_do_not_overlap():
    rows,base=samples()
    rows["start"][0] += 100000
    rows["start"][100] += 200000
    rows["slot"][101:] += 1
    rows["start"][101:] = rows["slot"][101:]*10**9//60
    report = analyze(rows,base)["wall_ns"]
    assert report["display"] == len(rows)*9000000
    assert report["late_start"] == 300000
    assert sum(report.values()) == rows["start"][-1]+rows["elapsed"][-1]
    assert report["between_slots"] > 0


def test_internal_costs_are_bounded_by_external_timing():
    from square_pacing import breakdown
    rows,_=samples()
    raw=f"SQUARE_TIMING {len(rows)} 100 200 300 400 500"
    assert breakdown(raw,rows)==dict(jni=100,verify=200,callback=300,other=400,gaps=500)
    for malformed in ("",raw+"\n"+raw, raw.replace(" 100 "," -1 "), raw.replace(" 100 "," 999999999999 "),
                      raw.replace(f" {len(rows)} "," 5 ")):
        with pytest.raises(ValueError):
            breakdown(malformed,rows)

"""Split measured JNI wall-clock totals into non-overlapping phases, without resimulation."""
import argparse
import json
import math
from pathlib import Path

PHASES = ("actuation", "acceleration", "constraint", "derivative_setup", "factor_solve", "state_update")
STAGES = ("brain","cast","axial","muscles","body")


def breakdown(report):
    if not report.get("specialized") or not report.get("actuation"):
        raise ValueError("Expected the specialized actuator path")
    training, total = report["cumulative_profile"]
    wall = report["decoupled_60hz_host"]["wall_ns"]/1e9
    if not math.isfinite(wall) or wall <= 0:
        raise ValueError("Invalid elapsed time")

    def cumulative(sample, expected):
        body = sample["body"]
        if body["substeps"]!=expected or set(body["step2_phases_us"])!=set(PHASES):
            raise ValueError("Unexpected phase configuration or clock")
        result = dict(zip(STAGES,sample["stage_s"],strict=True))
        for key in ("step1","step2","passive","normals"):
            result[key] = body[key+"_us"]/1e6
        result.update({name:body["step2_phases_us"][name]/1e6 for name in PHASES})
        return result

    a = cumulative(training,180000)
    b = cumulative(total,380000)
    probe = {k:b[k]-a[k] for k in a}
    for row in (a,probe,b):
        row["body_other"] = row["body"] - sum(row[k] for k in ("step1","step2","passive","normals"))
        row["step2_other"] = row["step2"] - sum(row[k] for k in PHASES)
        if any(not math.isfinite(v) or v<0 for v in row.values()):
            raise ValueError("Inconsistent nested timers")
    other = wall - sum(b[k] for k in STAGES)
    if other<0:
        raise ValueError("Clock shorter than measured stages")
    leaves = {k:v for k,v in b.items() if k not in ("body","step2")}
    leaves["other"] = other
    return dict(wall_s=wall, speed=38/wall, train_s=a, probe_s=probe, total_s=b,
                wall_percent={k:100*v/wall for k,v in leaves.items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    data = json.loads(parser.parse_args().report.read_text())
    if isinstance(data,list):
        data, = [r for r in data if r.get("specialized")]
    print(json.dumps(breakdown(data),indent=2,allow_nan=False))

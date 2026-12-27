"""Export the step 98 motor identity map, activation kinetics and thoracic LIF graph."""
from dataclasses import asdict
import json
from math import exp
from pathlib import Path

from run_brain_odor_navigation import make_larva
from oraclarva.research_baseline import baseline
from oraclarva.thoracic import thoracic_source_id


def _resolve_params(reference=None, parameters=None):
    if parameters is not None:
        return dict(parameters)
    if reference is not None:
        return dict(json.loads(Path(reference).read_text())["parameters"])
    return dict(baseline()["parameters"])


def export_muscles(directory, *, reference=None, parameters=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    larva, _ = make_larva(dict(_resolve_params(reference, parameters), seed=0))
    p, th = larva.protocol, larva.thoracic
    with (directory/"thoracic.lif").open("w") as out:
        net = th.network
        print("neuron_count", net.neuron_count, file=out)
        for key, value in asdict(net.config).items():
            print("config", key, value, file=out)
        for outgoing in net.outgoing:
            for s in outgoing:
                print("synapse", s.pre, s.post, s.current_a, s.kind, s.delay_steps, file=out)
    body = larva.body.mujoco
    dt = p.parameters["dt_s"]
    gain = larva.axial_config["named_fiber_body_coupling"]["active_tension_gain_model_units"]
    side_tau = larva.config["parameters"]["contralateral_relaxation_tau_s"]
    with (directory/"muscles.map").open("w") as out:
        print("OLMUSCLE1", len(p.labels), len(th.labels), len(body._act_index),
              larva.posterior_history.delay_steps, dt, gain, file=out)
        print(exp(-dt/p.parameters["relaxation_decay_tau_s"]), exp(-dt/side_tau),
              p.parameters["relaxation_gain_s_1"], p.index_by_id["premotor:A27h:A1"],
              th.index["relay:A27h:A1"], file=out)
        for n in range(1,7):
            for name, key in (("GDL","gdl"),("Ifb-Bwd","ifb"),("Canon-A18g","canon")):
                print(p.index_by_id[f"inhibitory:{name}:A{n}"],
                      p.parameters[key+"_relaxation_impulse"], file=out)
        print(len(th.a1_sources), file=out)
        for name in sorted(th.a1_sources):
            print(p.index_by_id[name], *(th.index[thoracic_source_id(seg,name)]
                                        for seg in ("T2","T3")), file=out)
        for pool, indices in ((p,p.index_by_id),(th,th.index)):
            model = pool.activation_model
            print(len(pool.projection.mappings), model.event_excitation, model.event_target, file=out)
            for m in pool.projection.mappings:
                seg, fid = m.segment_id, m.fiber_id
                posterior = body._act_index.get("A7"+fid[2:],-1) if seg=="A6" else -1
                print(indices[m.source_node_id], int(seg[1])-1, int(m.side=="right"),
                      body._act_index.get(fid,-1), posterior,
                      1.-exp(-dt/model.rise_tau_s_by_segment[seg]),
                      1.-exp(-dt/model.decay_tau_s_by_segment[seg]),
                      exp(-dt/model.excitation_decay_tau_s_by_segment[seg]),file=out)
        order = {m.fiber_id:i for i,m in enumerate(p.projection.mappings)}
        for i in range(1,7):
            ids = larva.axial.axial_fiber_ids_by_segment[f"A{i}"]
            for side in ("left","right"):
                members = [order[k] for k in ids if k.split(":")[1]==side]
                print(len(members), *members, file=out)
    return larva


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--reference", type=Path, default=None)
    args = parser.parse_args()
    export_muscles(args.directory, reference=args.reference)

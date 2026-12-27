"""Export the Step 98 axial LIF graph and its three descending inputs."""
from dataclasses import asdict
import json
from pathlib import Path

import run_brain_odor_navigation as nav
from oraclarva.research_baseline import baseline


def _resolve_params(reference=None, parameters=None):
    if parameters is not None:
        return dict(parameters)
    if reference is not None:
        return dict(json.loads(Path(reference).read_text())["parameters"])
    return dict(baseline()["parameters"])


def export_axial(path, *, shared_pair1_sez=False, reference=None, parameters=None):
    params = dict(_resolve_params(reference, parameters), seed=0)
    if shared_pair1_sez:
        params["axial_params"] = dict(params.get("axial_params") or {}, shared_pair1_sez=1)
    larva, labels = nav.make_larva(params)
    assert labels == ("descending:MDN", "premotor:A27h:A6", "descending:SEZ-DN1")
    p = larva.protocol
    net = p.network
    if net.lesioned:
        raise ValueError("Reference export requires intact network")
    with path.open("w") as out:
        print("neuron_count", net.neuron_count, file=out)
        for key, value in asdict(net.config).items():
            print("config", key, value, file=out)
        for outgoing in net.outgoing:
            for s in outgoing:
                print("synapse", s.pre, s.post, s.current_a, s.kind, s.delay_steps, file=out)
    with Path(str(path) + ".bridge").open("w") as out:
        for label in labels:
            print(p.index_by_id[label], p.parameters["brain_bridge_current_a_by_node"][label], file=out)
        print(p.parameters["sez_dn1_tonic_tau_s"], p.parameters["sez_dn1_tonic_fraction"], file=out)
        print(p.index_by_id[p.pair1_clock_label], p.parameters["pair1_gate_tau_s"],
              p.parameters["inhibitory_current_a"], file=out)
        print(*(p.index_by_id[f"premotor:A27h:A{i}"] for i in range(1, 7)), file=out)
    t = larva.transducer
    assert t.side_resolved and p.parameters["shortening_sensor_bilateral_min"] == 1
    segments = [f"A{i}" for i in range(1, 7)]
    assert [t.index_by_segment[k] for k in segments] == list(range(4, 10))
    with Path(str(path) + ".feedback").open("w") as out:
        print(*(t.body.node_clearance_m(i) for i in range(13)), file=out)
        print(*(t.rest_lengths_m[k] for k in segments), file=out)
        print(*(p.index_by_id["mechanosensory:shortening:" + k] for k in segments),
              *(p.index_by_id["mechanosensory:recovery:" + k] for k in ("A1", "A6")), file=out)
        print(*(t.parameters[k] for k in ("shortening_strain_threshold", "shortening_strain_gain",
                                         "shortening_rate_threshold_s_1", "shortening_rate_gain_s")), file=out)
        print(*(p.parameters[k] for k in ("recovery_rate_threshold_s_1", "recovery_rate_gain_s",
              "local_tension_gate_gain", "sensory_maximum_current_a", "sensory_adaptation_tau_s",
              "sensory_adaptation_fraction", "recovery_adaptation_fraction")), file=out)
    return larva, labels


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shared-pair1-sez", action="store_true")
    parser.add_argument("--reference", type=Path, default=None)
    args = parser.parse_args()
    export_axial(args.output, shared_pair1_sez=args.shared_pair1_sez, reference=args.reference)

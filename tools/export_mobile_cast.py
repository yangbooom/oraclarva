"""Export Step 98 steering and hold graphs, mappings and initial NumPy PCG64 state."""
from dataclasses import asdict
import json
from pathlib import Path

import run_brain_odor_navigation as nav
from oraclarva.hold_circuit import RELAY_A, TurnHoldCircuit
from oraclarva.research_baseline import baseline


def write_graph(path, network):
    if network.lesioned:
        raise ValueError("expected intact Step 98 graph")
    with path.open("w") as out:
        print("neuron_count", network.neuron_count, file=out)
        for key, value in asdict(network.config).items():
            print("config", key, value, file=out)
        for row in network.outgoing:
            for syn in row:
                print("synapse", syn.pre, syn.post, syn.current_a, syn.kind, syn.delay_steps, file=out)


def _resolve_params(reference=None, parameters=None):
    if parameters is not None:
        return dict(parameters)
    if reference is not None:
        return dict(json.loads(Path(reference).read_text())["parameters"])
    return dict(baseline()["parameters"])


def export_cast(path, seed=0, *, reference=None, parameters=None):
    """No simulation. A fresh larva is returned for isolated parity checks."""
    path = Path(path)
    params = _resolve_params(reference, parameters)
    larva, _ = nav.make_larva(dict(params, seed=seed))
    c, h = larva.circuit, larva.turn_hold
    axial, thor = larva.protocol.index_by_id, larva.thoracic.index
    sides = ("left", "right")
    segments = ("T1", "T2", "T3", "A1", "A2", "A3", "A4", "A5", "A6")
    p, g = c.parameters, c.cast
    tonic_tau = float(g.get("tonic_tau_s", 0.0))
    tonic_fraction = float(g.get("tonic_fraction", 0.0))
    tonic_init_gate = float(g.get("tonic_init_gate", 0.0))
    if (not isinstance(h, TurnHoldCircuit) or h.shift != 1 or h.segments != segments
            or tuple(c.segments) != segments[3:6] or c.premotor_levels != 1
            or p["motor_delay_s"] != .001 or not g["background_balanced"]
            or tonic_tau < 0.0 or tonic_fraction < 0.0 or tonic_init_gate < 0.0
            or c.network.config.dt_s != .001 or h.dt_s != .001):
        raise ValueError("unsupported cast/hold configuration")
    expected = ([f"field_sensory:{x}" for x in sides] +
                [f"premotor:steering:{s}:{x}" for s in c.segments for x in sides] +
                [f"cast:{x}" for x in sides])
    hold = ([f"in:cast:{x}" for x in sides] + [f"in:wave:{s}" for s in segments] +
            [f"hold:{s}:{x}" for s in segments for x in sides] +
            [f"and:{s}:{x}" for s in segments[1:] for x in sides])
    if list(c.labels) != expected or list(h.labels) != hold:
        raise ValueError("unexpected neural layout")
    pcg = c._cast_rng.bit_generator.state
    if pcg["bit_generator"] != "PCG64" or pcg["has_uint32"]:
        raise ValueError("expected fresh NumPy PCG64")
    write_graph(Path(str(path) + ".steer"), c.network)
    write_graph(Path(str(path) + ".hold"), h.network)
    with path.open("w") as out:
        tag = "OLCAST02" if tonic_tau > 0.0 else "OLCAST01"
        print(tag, len(axial), len(thor), file=out)
        for key in ("state", "inc"):
            value = pcg["state"][key]
            print(value >> 64, value % 2**64, file=out)
        print(p["brain_steering_current_a"], p["brain_steering_crossed_inhibition_a"],
              p["contralateral_relaxation_s_1"], p["contralateral_relaxation_tau_s"], file=out)
        print(*(g[k] for k in ("gate_tau_s", "gate_current_a", "adaptation_tau_s",
                                "adaptation_current_a", "steering_input_current_a",
                                "background_hz", "background_current_a")), file=out)
        if tonic_tau > 0.0:
            print(tonic_tau, tonic_fraction, tonic_init_gate, file=out)
        print(RELAY_A, h.hold_weight_a, file=out)
        for s in c.segments:
            for side in sides:
                sources = c.level_sources_by_channel[s, side][0]
                if any((source in larva.thoracic.a1_sources) != (s == "A1") for source in sources):
                    raise ValueError("unexpected A1 motor identity")
                print(p["motor_current_a"] * p["motor_current_scale_by_segment"][s],
                      len(sources), *(axial[k] for k in sources), file=out)
        for s in segments:
            index = thor if s.startswith("T") else axial
            for side in sides:
                sources = h.sources[s, side]
                print(int(s in h.cast_window), len(sources), *(index[k] for k in sources), file=out)
    return larva


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reference", type=Path, default=None)
    args = parser.parse_args()
    export_cast(args.output, args.seed, reference=args.reference)

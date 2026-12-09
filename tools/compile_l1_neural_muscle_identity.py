"""Compile neural-output to named-muscle identity mappings.

This compiler joins the published A1 motor-neuron target crosswalk and the
explicitly ANATOMY_DERIVED A2-A6 motor-target proxies to the 358-fiber
abdominal identity atlas.  It creates identity events only: no NMJ position,
attachment, activation dynamics, CSA, force, or line of action is implied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OBSERVED_PATH = ROOT / "data" / "connectome" / "l1_a03o_motor_path_v0.json"
DERIVED_PATH = (
    ROOT / "data" / "connectome" / "l1_a03o_segmental_projection_v0.json"
)
ATLAS_PATH = ROOT / "data" / "muscles" / "l1_abdominal_muscle_template_v0.json"
OUTPUT_PATH = (
    ROOT / "data" / "neuromuscular" / "l1_neural_muscle_identity_v0.json"
)
ZARIN_TABLE_PATH = ROOT / "data" / "neuromuscular" / "zarin_2019_table1.json"
ZARIN_SNAPSHOT_PATH = ROOT / "data" / "neuromuscular" / "zarin_2019_catmaid_snapshot.json"
OUTPUT_V1_PATH = (
    ROOT / "data" / "neuromuscular" / "l1_neural_muscle_identity_v1.json"
)
OUTPUT_V2_PATH = (
    ROOT / "data" / "neuromuscular" / "l1_neural_muscle_identity_v2.json"
)
SEGMENTS = ("A1", "A2", "A3", "A4", "A5", "A6")
# muscles without attachment coordinates in the A1 hemisegment geometry (M25 VT1
# is absent from A1, the reference segment), so no body can apply their force
NO_ATTACHMENT_MUSCLES = frozenset({"25"})


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain an object")
    return value


def _fiber_id(segment: str, side: str, number: str, synonym: str) -> str:
    return f"{segment}:{side}:M{number}:{synonym}"


def compile_mapping() -> dict[str, Any]:
    observed = _load(OBSERVED_PATH)
    derived = _load(DERIVED_PATH)
    atlas = _load(ATLAS_PATH)
    if observed.get("model_id") != "dmel_l1_a03o_motor_path_v0":
        raise ValueError("unexpected observed A03o motor path")
    if derived.get("model_id") != "dmel_l1_a03o_segmental_projection_v0":
        raise ValueError("unexpected derived A03o segmental projection")
    if atlas.get("model_id") != "dmel_l1_abdominal_muscle_template_v0":
        raise ValueError("unexpected abdominal muscle atlas")

    template = {str(item["number"]): item for item in atlas["muscles"]}
    if tuple(template) != tuple(str(number) for number in range(1, 31)):
        raise ValueError("muscle atlas template changed")

    mappings: list[dict[str, Any]] = []
    for neuron in observed["neurons"]:
        if neuron.get("segment") != "A1" or neuron.get("provenance") != "MEASURED_PUBLISHED":
            raise ValueError("observed motor identity boundary changed")
        for target in neuron["target_muscles"]:
            number = str(target["number"])
            muscle = template[number]
            if target["synonym"] != muscle["synonym"]:
                raise ValueError(f"muscle synonym mismatch for M{number}")
            mappings.append(
                {
                    "source_node_id": neuron["node_id"],
                    "fiber_id": _fiber_id(
                        "A1", neuron["side"], number, muscle["synonym"]
                    ),
                    "segment": "A1",
                    "side": neuron["side"],
                    "muscle": {
                        "number": number,
                        "synonym": muscle["synonym"],
                        "spatial_group": muscle["spatial_group"],
                    },
                    "mapping_role": "observed_motor_identity_to_named_muscle",
                    "mapping_provenance": "MEASURED_PUBLISHED",
                }
            )

    observed_count = len(mappings)
    for target in derived["motor_target_channels"]:
        if target.get("provenance") != "ANATOMY_DERIVED":
            raise ValueError("derived target provenance changed")
        muscle = target["target_muscle"]
        number = str(muscle["number"])
        atlas_muscle = template[number]
        if (
            muscle["synonym"] != atlas_muscle["synonym"]
            or muscle["spatial_group"] != atlas_muscle["spatial_group"]
        ):
            raise ValueError(f"derived muscle identity mismatch for M{number}")
        mappings.append(
            {
                "source_node_id": target["node_id"],
                "fiber_id": _fiber_id(
                    target["segment"], target["side"], number, muscle["synonym"]
                ),
                "segment": target["segment"],
                "side": target["side"],
                "muscle": dict(muscle),
                "mapping_role": "derived_motor_target_to_named_muscle",
                "mapping_provenance": "ANATOMY_DERIVED",
            }
        )

    fiber_ids = [item["fiber_id"] for item in mappings]
    pairs = [(item["source_node_id"], item["fiber_id"]) for item in mappings]
    if observed_count != 16 or len(mappings) != 146:
        raise ValueError("expected 16 observed and 130 derived identity mappings")
    if len(fiber_ids) != len(set(fiber_ids)) or len(pairs) != len(set(pairs)):
        raise ValueError("neural-muscle identity mapping must be one-to-one by fiber")

    return {
        "schema_version": 1,
        "model_id": "dmel_l1_neural_muscle_identity_v0",
        "status": "identity_event_mapping_only_not_activation_or_mechanics",
        "stage": "L1",
        "sources": [
            {
                "model_id": observed["model_id"],
                "local_artifact": str(OBSERVED_PATH.relative_to(ROOT)),
                "used_for": "observed A1 motor identities and published target-muscle crosswalk",
                "provenance": "MEASURED_PUBLISHED",
            },
            {
                "model_id": derived["model_id"],
                "local_artifact": str(DERIVED_PATH.relative_to(ROOT)),
                "used_for": "A2-A6 motor-target proxies",
                "provenance": "ANATOMY_DERIVED",
            },
            {
                "model_id": atlas["model_id"],
                "local_artifact": str(ATLAS_PATH.relative_to(ROOT)),
                "used_for": "358-fiber A1-A6 identity namespace",
                "provenance": "MEASURED_PUBLISHED_AND_ANATOMY_DERIVED",
            },
        ],
        "event_semantics": {
            "rule": "one source-node spike emits one event to each explicitly mapped named fiber unless that fiber is lesioned",
            "provenance": "ANATOMY_DERIVED",
            "activation_dynamics_executed": False,
            "individual_geometry_executed": False,
            "mechanical_force_executed": False,
            "nmj_location_claimed": False,
        },
        "summary": {
            "atlas_fibers": 358,
            "mapped_unique_fibers": len(set(fiber_ids)),
            "unmapped_fibers": 358 - len(set(fiber_ids)),
            "observed_a1_motor_identities": len(observed["neurons"]),
            "observed_a1_identity_mappings": observed_count,
            "derived_a2_a6_identity_mappings": len(mappings) - observed_count,
            "total_identity_mappings": len(mappings),
            "blocked_segments": ["A7"],
        },
        "mappings": mappings,
        "limitations": [
            "A1 mappings preserve published motor-to-muscle identity targets but do not locate individual NMJs.",
            "A2-A6 mappings terminate anatomy-derived target proxies and do not claim identified segmental motor neurons.",
            "The remaining 212 atlas fibers receive no event; missing neural evidence is not filled by uniform recruitment.",
            "Events are discrete causal bookkeeping only; spike-to-activation dynamics are deferred to the next model stage.",
            "No attachment, rest length, CSA, force gain, material law, or muscle actuator is introduced.",
            "A7 remains blocked.",
        ],
        "release_validated": False,
    }


def compile_mapping_v1() -> dict[str, Any]:
    """All Ib motor neurons of Zarin et al. 2019 Table 1, one source per fiber.

    A1 sources are the reconstructed CATMAID neurons (MEASURED_PUBLISHED; MN25
    is reconstructed in A2, so its A2 neurons are observed and the other
    segments are derived). Other segments get one derived node per motor class
    and side (segmental homology; ANATOMY_DERIVED). When Table 1 lists a
    muscle under two Ib classes, the v0 (A03o path) assignment wins, otherwise
    the class listed first in Table 1. Type Is/II/III broad motor neurons are
    not mapped in v1.
    """
    table = _load(ZARIN_TABLE_PATH)
    snapshot = _load(ZARIN_SNAPSHOT_PATH)
    atlas = _load(ATLAS_PATH)
    v0 = compile_mapping()
    template = {str(item["number"]): item for item in atlas["muscles"]}
    ib = [row for row in table["rows"] if row["synapse_type"] == "Ib"]
    neurons: dict[str, dict[str, str]] = {}
    for neuron in snapshot["neurons"]:
        name = (neuron.get("neuron_name") or "").strip()
        if not name:
            continue
        cls = name.split()[0]
        suffix = name[-3:]
        side = {"l": "left", "r": "right"}[suffix[-1]]
        neurons.setdefault(cls, {})[side] = (neuron["neuron_id"], suffix[:2])
    v0_class_by_number: dict[str, str] = {}
    skid_to_class = {
        skid: cls for cls, sides in neurons.items() for skid, _ in sides.values()
    }
    for item in v0["mappings"]:
        if item["segment"] == "A1" and item["source_node_id"].startswith("motor_identity:"):
            skid = item["source_node_id"].split(":")[1]
            v0_class_by_number[item["muscle"]["number"]] = skid_to_class[skid]
    class_by_number: dict[str, str] = {}
    for row in ib:
        for number, synonym, _ in row["targets"]:
            if template[str(number)]["synonym"] != synonym:
                raise ValueError(f"Table 1 synonym mismatch for M{number}")
            class_by_number.setdefault(str(number), row["class_id"])
    class_by_number.update(v0_class_by_number)
    a1_missing = {str(n) for n in atlas["scope"]["A1_missing_muscles"]}
    atlas_fibers = {
        (segment, side, str(item["number"]))
        for item in atlas["muscles"]
        for segment in SEGMENTS
        for side in ("left", "right")
        if not (segment == "A1" and str(item["number"]) in a1_missing)
    }
    mappings: list[dict[str, Any]] = []
    for segment in SEGMENTS:
        for side in ("left", "right"):
            for number in sorted(class_by_number, key=int):
                if (segment, side, number) not in atlas_fibers or number in NO_ATTACHMENT_MUSCLES:
                    continue
                cls = class_by_number[number]
                skid, seg_code = neurons[cls][side]
                observed_segment = "A" + seg_code[1]
                muscle = template[number]
                if segment == observed_segment:
                    source = f"motor_identity:{skid}:{side}"
                    role, provenance = "observed_motor_identity_to_named_muscle", "MEASURED_PUBLISHED"
                else:
                    source = f"derived_motor_identity:{segment}:{side}:{cls}"
                    role, provenance = "derived_motor_identity_to_named_muscle", "ANATOMY_DERIVED"
                mappings.append(
                    {
                        "source_node_id": source,
                        "fiber_id": _fiber_id(segment, side, number, muscle["synonym"]),
                        "segment": segment,
                        "side": side,
                        "muscle": {
                            "number": number,
                            "synonym": muscle["synonym"],
                            "spatial_group": muscle["spatial_group"],
                        },
                        "motor_class": cls,
                        "mapping_role": role,
                        "mapping_provenance": provenance,
                    }
                )
    fiber_ids = [item["fiber_id"] for item in mappings]
    if len(fiber_ids) != len(set(fiber_ids)):
        raise ValueError("v1 mapping must be one source per fiber")
    observed = sum(item["mapping_provenance"] == "MEASURED_PUBLISHED" for item in mappings)
    return {
        "schema_version": 1,
        "model_id": "dmel_l1_neural_muscle_identity_v1",
        "status": "identity_event_mapping_only_not_activation_or_mechanics",
        "stage": "L1",
        "sources": [
            {
                "source_id": table["source_id"],
                "local_artifact": str(ZARIN_TABLE_PATH.relative_to(ROOT)),
                "used_for": "Ib motor-neuron classes and their target muscles",
                "provenance": "MEASURED_PUBLISHED",
            },
            {
                "source_id": snapshot["source_id"],
                "local_artifact": str(ZARIN_SNAPSHOT_PATH.relative_to(ROOT)),
                "used_for": "A1 (MN25: A2) reconstructed motor neurons, left and right",
                "provenance": "MEASURED_PUBLISHED",
            },
            {
                "model_id": v0["model_id"],
                "used_for": "tie-break for muscles listed under two Ib classes",
                "provenance": "MEASURED_PUBLISHED",
            },
            {
                "model_id": atlas["model_id"],
                "local_artifact": str(ATLAS_PATH.relative_to(ROOT)),
                "used_for": "358-fiber A1-A6 identity namespace",
                "provenance": "MEASURED_PUBLISHED_AND_ANATOMY_DERIVED",
            },
        ],
        "event_semantics": dict(v0["event_semantics"]),
        "summary": {
            "atlas_fibers": len(atlas_fibers),
            "mapped_unique_fibers": len(set(fiber_ids)),
            "unmapped_fibers": len(atlas_fibers) - len(set(fiber_ids)),
            "unmapped_muscles": sorted({n for _, _, n in atlas_fibers} - {item["muscle"]["number"] for item in mappings}, key=int),
            "observed_identity_mappings": observed,
            "derived_identity_mappings": len(mappings) - observed,
            "total_identity_mappings": len(mappings),
            "ib_motor_classes": len({item["motor_class"] for item in mappings}),
            "blocked_segments": ["A7"],
        },
        "mappings": mappings,
        "limitations": [
            "Only type Ib motor neurons are mapped; broad Is, II and III motor neurons are not.",
            "Segments other than the reconstructed one use one derived node per motor class and side (segmental homology), not identified neurons.",
            "Muscles listed under two Ib classes are assigned to one class (v0 assignment, else first in Table 1).",
            "M12 (VL1) has no Ib class in Table 1 and M25 (VT1) has no attachment coordinates (absent from A1); both are unmapped.",
            "Events are identity bookkeeping only; activation dynamics, attachments and forces live in later stages.",
            "A7 remains blocked.",
        ],
        "release_validated": False,
    }


def compile_mapping_v2() -> dict[str, Any]:
    """v1 plus type-Is motor neurons for muscles that have no Ib class.

    Zarin et al. 2019 Table 1 lists M12 (VL1) under MN12 (type III) and the
    broad type-Is neuron MNISNb/d-Is (RP5) only, so v1 leaves VL1 undriven.
    v2 maps every such muscle to its Table 1 type-Is class: A1 from the
    reconstructed neurons (MEASURED_PUBLISHED), A2-A6 one derived node per
    class and side (ANATOMY_DERIVED). Muscles that already have an Ib source
    keep it (one source per fiber); Is co-innervation of Ib muscles and type
    II/III neurons are still not mapped (step 41).
    """
    v1 = compile_mapping_v1()
    table = _load(ZARIN_TABLE_PATH)
    snapshot = _load(ZARIN_SNAPSHOT_PATH)
    atlas = _load(ATLAS_PATH)
    template = {str(item["number"]): item for item in atlas["muscles"]}
    neurons: dict[str, dict[str, tuple[str, str]]] = {}
    for neuron in snapshot["neurons"]:
        name = (neuron.get("neuron_name") or "").strip()
        if not name:
            continue
        cls = name.split()[0]
        suffix = name[-3:]
        side = {"l": "left", "r": "right"}[suffix[-1]]
        neurons.setdefault(cls, {})[side] = (neuron["neuron_id"], suffix[:2])
    mapped_numbers = {item["muscle"]["number"] for item in v1["mappings"]}
    is_class_by_number: dict[str, str] = {}
    for row in table["rows"]:
        if row["synapse_type"] != "Is":
            continue
        for number, synonym, _ in row["targets"]:
            number = str(number)
            if template[number]["synonym"] != synonym:
                raise ValueError(f"Table 1 synonym mismatch for M{number}")
            if number not in mapped_numbers and number not in NO_ATTACHMENT_MUSCLES:
                is_class_by_number.setdefault(number, row["class_id"])
    a1_missing = {str(n) for n in atlas["scope"]["A1_missing_muscles"]}
    added: list[dict[str, Any]] = []
    for segment in SEGMENTS:
        for side in ("left", "right"):
            for number in sorted(is_class_by_number, key=int):
                if segment == "A1" and number in a1_missing:
                    continue
                cls = is_class_by_number[number]
                skid, seg_code = neurons[cls][side]
                muscle = template[number]
                if segment == "A" + seg_code[1]:
                    source = f"motor_identity:{skid}:{side}"
                    role, provenance = "observed_motor_identity_to_named_muscle", "MEASURED_PUBLISHED"
                else:
                    source = f"derived_motor_identity:{segment}:{side}:{cls}"
                    role, provenance = "derived_motor_identity_to_named_muscle", "ANATOMY_DERIVED"
                added.append(
                    {
                        "source_node_id": source,
                        "fiber_id": _fiber_id(segment, side, number, muscle["synonym"]),
                        "segment": segment,
                        "side": side,
                        "muscle": {
                            "number": number,
                            "synonym": muscle["synonym"],
                            "spatial_group": muscle["spatial_group"],
                        },
                        "motor_class": cls,
                        "mapping_role": role,
                        "mapping_provenance": provenance,
                    }
                )
    mappings = list(v1["mappings"]) + added
    fiber_ids = [item["fiber_id"] for item in mappings]
    if len(fiber_ids) != len(set(fiber_ids)):
        raise ValueError("v2 mapping must be one source per fiber")
    observed = sum(item["mapping_provenance"] == "MEASURED_PUBLISHED" for item in mappings)
    summary = dict(v1["summary"])
    atlas_fibers = summary["atlas_fibers"]
    summary.update(
        {
            "mapped_unique_fibers": len(set(fiber_ids)),
            "unmapped_fibers": atlas_fibers - len(set(fiber_ids)),
            "unmapped_muscles": sorted(set(summary["unmapped_muscles"]) - set(is_class_by_number), key=int),
            "observed_identity_mappings": observed,
            "derived_identity_mappings": len(mappings) - observed,
            "total_identity_mappings": len(mappings),
            "is_motor_classes": len(set(is_class_by_number.values())),
            "is_mapped_muscles": sorted(is_class_by_number, key=int),
        }
    )
    return {
        **v1,
        "model_id": "dmel_l1_neural_muscle_identity_v2",
        "sources": list(v1["sources"])
        + [
            {
                "source_id": table["source_id"],
                "local_artifact": str(ZARIN_TABLE_PATH.relative_to(ROOT)),
                "used_for": "type-Is classes for muscles without an Ib class (M12 VL1 <- MNISNb/d-Is RP5)",
                "provenance": "MEASURED_PUBLISHED",
            }
        ],
        "summary": summary,
        "mappings": mappings,
        "limitations": [
            "Type Ib motor neurons for all Ib muscles; type Is (MNISNb/d-Is, RP5) only for muscles without an Ib class (M12 VL1). Is co-innervation of Ib muscles and type II/III neurons are not mapped.",
        ]
        + [x for x in v1["limitations"] if not x.startswith(("Only type Ib", "M12 (VL1)"))]
        + ["M25 (VT1) has no attachment coordinates (absent from A1) and is unmapped."],
    }


def render_mapping() -> str:
    return json.dumps(compile_mapping(), indent=2, ensure_ascii=False) + "\n"


def render_mapping_v1() -> str:
    return json.dumps(compile_mapping_v1(), indent=2, ensure_ascii=False) + "\n"


def render_mapping_v2() -> str:
    return json.dumps(compile_mapping_v2(), indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile neural-output to named-muscle identity mappings"
    )
    parser.add_argument("--version", choices=("v0", "v1", "v2"), default="v0")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = {"v0": OUTPUT_PATH, "v1": OUTPUT_V1_PATH, "v2": OUTPUT_V2_PATH}[args.version]
    rendered = {"v0": render_mapping, "v1": render_mapping_v1, "v2": render_mapping_v2}[args.version]()
    if args.check:
        if not args.output.exists() or args.output.read_text(encoding="utf-8") != rendered:
            print(f"generated neural-muscle identity mapping is stale: {args.output}")
            return 1
        print("generated neural-muscle identity mapping is current")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"wrote {args.output.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

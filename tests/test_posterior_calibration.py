import json

import pytest

from oraclarva.body import l1_30h_spec_path, load_body_spec
from oraclarva.kinematics import default_kinematic_path
from oraclarva.posterior_calibration import calibrate_posterior


def test_preserves_total_and_unobserved_ratios():
    original = load_body_spec(l1_30h_spec_path())
    spec, lead_ms = calibrate_posterior()
    lengths = {g.id: g.rest_length_m * 1e6 for g in spec.segment_geometry()}
    assert lead_ms == 368
    assert sum(lengths.values()) == pytest.approx(1290)
    assert lengths["T3"] == pytest.approx(123.54649117)
    assert lengths["A7"] == pytest.approx(123.14573407)
    assert lengths["PSC"] / lengths["T1"] == pytest.approx(0.08 / 0.075)
    assert spec.model_id != original.model_id
    assert [r["length_fraction"] for r in spec.raw["segments"]] == [s.length_fraction for s in spec.segments]
    assert spec.raw["posterior_calibration"]["source_indices"] == [0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16]


def test_validation_rows_never_contribute_and_duplicate_animals_fail(tmp_path):
    data = json.loads(default_kinematic_path().read_text())
    for row in data["animal_records"]:
        if row["split"] == "validation":
            row.clear()
            row["split"] = "validation"
    path = tmp_path / "cohort.json"
    path.write_text(json.dumps(data))
    assert calibrate_posterior(path) == calibrate_posterior()
    data["animal_records"][0] = data["animal_records"][1]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="calibration"):
        calibrate_posterior(path)


def test_posterior_history_tracks_the_source_at_emission():
    from oraclarva.muscles import NeuralMuscleActivationFrame
    from oraclarva.posterior_calibration import PosteriorHistory

    history = PosteriorHistory(2, {"A6:left:M1": "mn6"})
    sources = {"A6:left:M1": "mn6", "A5:left:M1": "mn5"}
    times = {}
    traces = {}
    for i in range(3):
        times.update({"A6:left:M1": i * .001, "A5:left:M1": i * .001})
        traces["mn6"] = {"motor_spike_time_s": i * .001}
        frame = NeuralMuscleActivationFrame(
            (i + 1) * .001, {"A6:left:M1": .2 + i * .1, "A5:left:M1": .6},
            ("A6:left:M1",), {"A6:left:M1": "mn6"}, {"A6:left:M1": i * .001},
            {"A6:left:M1": "test"},
        )
        delayed, src, ts, feedback = history.advance(frame, sources, times, traces)
        assert history.a7 == {"A7:left:M1": .2 + i * .1}
        assert history.a7_spikes["A7:left:M1"] == i * .001
        assert delayed.time_s == frame.time_s
        assert delayed.activations["A5:left:M1"] == .6
        assert ts["A5:left:M1"] == i * .001
        if i < 2:
            assert delayed.activations["A6:left:M1"] == 0
            assert not delayed.applied_event_fibers and "mn6" not in feedback
            assert src["A6:left:M1"] is None
        else:
            assert delayed.activations["A6:left:M1"] == .2
            assert delayed.applied_spike_time_s_by_fiber["A6:left:M1"] == 0
            assert ts["A6:left:M1"] == feedback["mn6"]["motor_spike_time_s"] == 0
            assert src["A6:left:M1"] == "mn6"
    assert times["A6:left:M1"] == .002


def test_step92_options_are_explicit_and_instance_local():
    pytest.importorskip("mujoco")
    from oraclarva.steering import AxialSteeringLarva, cast_body_config

    config = cast_body_config()
    p = config["parameters"]
    p.update(posterior_calibration=True, t1_wave_only=True,
             thoracic_homolog_segments=["T1", "T2", "T3"], thoracic_forward_wave=True)
    with pytest.raises(ValueError, match="mujoco"):
        AxialSteeringLarva(config)
    p["body_engine"] = "mujoco"
    a, b = AxialSteeringLarva(config), AxialSteeringLarva(config)
    assert a.posterior_history is not b.posterior_history
    assert a.posterior_history.delay_steps == 368
    assert a.thoracic.wave_only == {"T1"}
    assert "A7" in a.body.mujoco.params.thoracic_homolog_segments
    assert a.body.mujoco.spec.model_id.endswith("_greaney_calibration")


def test_wave_only_receives_the_wave_but_no_steering_drive():
    pytest.importorskip("mujoco")
    from oraclarva.steering import AxialSteeringLarva, cast_body_config

    config = cast_body_config()
    config["parameters"].update(
        body_engine="mujoco", t1_wave_only=True, thoracic_forward_wave=True,
        thoracic_homolog_segments=["T1", "T2", "T3"],
        turn_hold={"model": "lif", "hold_current_a": 2e-10, "shift": 1},
    )
    larva = AxialSteeringLarva(config)
    assert larva.turn_hold.cast_window == ("T2", "T3", "A1", "A2")
    pool = larva.thoracic
    currents = dict.fromkeys(pool.a1_sources, 1.8e-9)
    for i in range(100):
        acts = pool.step(i * .001, currents, {})
    assert max(v for k, v in acts.items() if k.startswith("T1:")) == 0
    assert max(v for k, v in acts.items() if k.startswith("T2:")) > 0
    for i in range(100, 2200):
        acts = pool.step(i * .001, {}, {}, a27h_a1_spiked=i == 100)
    assert max(v for k, v in acts.items() if k.startswith("T1:")) > 0

from oraclarva.turn_hold import TurnHoldRegister

ORDER = ("T2", "T3", "A1", "A2", "A3", "A4", "A5", "A6")


def make():
    sources = {(s, side): [f"mn:{s}:{side}"] for s in ORDER for side in ("left", "right")}
    return TurnHoldRegister(ORDER, ORDER[:4], sources, 1e-10, shift=2)


def test_cast_sets_window_on_its_side_and_clears_the_other():
    r = make()
    r.cast_spike("right", 0.0)
    r.cast_spike("left", 0.1)
    on = {k for k, g in r.gate.items() if g > 0}
    assert on == {(s, "left") for s in ORDER[:4]}
    currents = r.motor_currents()
    assert set(currents) == {f"mn:{s}:left" for s in ORDER[:4]}
    origins = r.motor_origins()
    o = origins["mn:A1:left"]
    assert o["sensor_node_id"] == "cast:left" and o["sensor_spike_time_s"] < o["premotor_spike_time_s"]


def test_one_forward_wave_hands_the_bend_back_two_segments():
    r = make()
    r.cast_spike("left", 0.0)
    for t, segment in enumerate(reversed(ORDER)):  # wave runs posterior -> anterior
        r.wave_spike(segment, 1.0 + 0.1 * t)
    on = sorted((ORDER.index(s) for (s, side), g in r.gate.items() if g > 0 and side == "left"))
    assert on == [2, 3, 4, 5]  # A1-A4
    # a repeated spike of the same segment in the same wave changes nothing
    before = dict(r.gate)
    r.wave_spike("A2", 2.0)
    assert r.gate == before


def test_without_a_cast_waves_leave_the_register_empty():
    r = make()
    for segment in reversed(ORDER):
        r.wave_spike(segment, 1.0)
    assert not r.motor_currents()

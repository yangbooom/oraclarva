from oraclarva.hold_circuit import TurnHoldCircuit

ORDER = ("T2", "T3", "A1", "A2", "A3", "A4", "A5", "A6")
DT = 1e-3


def make():
    sources = {(s, side): [f"mn:{s}:{side}"] for s in ORDER for side in ("left", "right")}
    return TurnHoldCircuit(ORDER, ORDER[:4], sources, 2e-10, shift=2)


def run(c, t0, seconds, events=()):
    """Advance; events: {step offset: [("cast", side) | ("wave", segment)]}."""
    events = dict(events)
    n0 = round(t0 / DT)
    for k in range(round(seconds / DT)):
        for kind, arg in events.get(k, ()):
            (c.cast_spike if kind == "cast" else c.wave_spike)(arg, (n0 + k) * DT, DT)
        c.advance((n0 + k) * DT, DT)
    return t0 + seconds


def active(c, side="left"):
    return sorted(ORDER.index(s) for (s, x), on in c.hold_active().items() if on and x == side)


def test_cast_sets_window_on_its_side_and_clears_the_other():
    c = make()
    t = run(c, 0.0, 0.5, {0: [("cast", "right")], 100: [("cast", "left")]})
    t = run(c, t, 0.5)
    assert active(c, "left") == [0, 1, 2, 3]
    assert active(c, "right") == []
    currents = c.motor_currents()
    assert set(currents) == {f"mn:{s}:left" for s in ORDER[:4]}
    o = c.motor_origins()["mn:A1:left"]
    assert o["sensor_node_id"] == "cast:left" and o["sensor_spike_time_s"] < o["premotor_spike_time_s"]


def test_hold_persists_without_input():
    c = make()
    t = run(c, 0.0, 0.1, {0: [("cast", "left")]})
    run(c, t, 5.0)
    assert active(c) == [0, 1, 2, 3]


def test_one_forward_wave_hands_the_bend_back_two_segments():
    c = make()
    t = run(c, 0.0, 0.5, {0: [("cast", "left")]})
    # wave runs posterior -> anterior, 0.3 s per segment
    wave = {round(0.3 * i / DT): [("wave", s)] for i, s in enumerate(reversed(ORDER))}
    t = run(c, t, 3.0, wave)
    assert active(c) == [2, 3, 4, 5]  # A1-A4
    assert c.motor_origins()["mn:A4:left"]["sensor_node_id"] == "cast:left"


def test_a_premotor_burst_within_the_wave_changes_nothing():
    c = make()
    t = run(c, 0.0, 0.5, {0: [("cast", "left")]})
    wave = {round(0.3 * i / DT): [("wave", s)] for i, s in enumerate(reversed(ORDER))}
    a2 = round(0.3 * list(reversed(ORDER)).index("A2") / DT)
    wave[a2 + 20] = [("wave", "A2")]  # second A2 spike 20 ms later
    run(c, t, 3.0, wave)
    assert active(c) == [2, 3, 4, 5]


def test_without_a_cast_waves_leave_the_circuit_silent():
    c = make()
    wave = {round(0.3 * i / DT): [("wave", s)] for i, s in enumerate(reversed(ORDER))}
    run(c, 0.0, 3.0, wave)
    assert active(c) == [] and active(c, "right") == []
    assert c.motor_currents() == {}


def test_alternating_cast_spikes_never_hold_both_sides():
    # brain-driven casts fire both cast neurons within milliseconds; a hold on
    # both sides cancels the bend. Random alternating sequences: never both
    # sides, nearly always exactly one.
    import random

    rng = random.Random(0)
    exactly_one = 0
    for _ in range(40):
        t, events, side = 0, {}, rng.choice(["left", "right"])
        for _ in range(rng.randint(2, 6)):
            t += rng.choice([1, 2, 3, 5, 8, 13, 20, 40, 80, 150, 300])
            side = "left" if side == "right" else "right"
            events.setdefault(t, []).append(("cast", side))
        c = make()
        run(c, run(c, 0.0, 0.8, events), 0.5)
        held_left, held_right = active(c, "left") != [], active(c, "right") != []
        assert not (held_left and held_right)
        exactly_one += held_left != held_right
    assert exactly_one >= 36

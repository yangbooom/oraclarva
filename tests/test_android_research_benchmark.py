import unittest
from unittest.mock import patch
import json
from tools.benchmark_android_research import summarize, collect


class AndroidBenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.raw = dict(schema=1, manifest_sha256="f"*64, warmup_ms=100, batch_ms=10,
                        duration_ms=40, ticks=140, wall_ns=110000000,
                        latency_ns=[40000000,10000000,20000000,30000000])

    def test_wall_includes_gaps_and_nearest_rank(self):
        stats = summarize(self.raw)
        self.assertEqual(stats["wall_s_per_sim_s"], 2.75)
        self.assertAlmostEqual(stats["sim_s_per_wall_s"], 1/2.75)
        self.assertEqual(stats["batch_ms_p50"], 20)
        self.assertEqual(stats["batch_ms_p95"], 40)

    def test_reject_incomplete_runs(self):
        for change in (dict(ticks=139), dict(wall_ns=1), dict(batch_ms=0),
                       dict(duration_ms=41), dict(latency_ns=[1,2,3,-1])):
            with self.assertRaises(ValueError):
                summarize(self.raw | change)

    @patch("tools.benchmark_android_research.subprocess.check_output")
    def test_reject_mixed_or_ambiguous_results(self, run):
        report = "INSTRUMENTATION_RESULT: research=" + json.dumps(self.raw) + "\nINSTRUMENTATION_CODE: -1\n"
        for bad in (report+"INSTRUMENTATION_CODE: 0\n", report+"INSTRUMENTATION_ABORTED: failed\n",
                    "INSTRUMENTATION_RESULT: error=crashed\n"+report,
                    report.replace('"schema": 1', '"schema": 0, "schema": 1'),
                    report.replace('"schema": 1', '"schema": 1, "bad": NaN'),
                    report.replace('"batch_ms": 10', '"batch_ms": 10.0')):
            run.return_value = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                collect("adb", "phone", 100, 40, 10, "f"*64)

    @patch("tools.benchmark_android_research.subprocess.check_output")
    def test_instrumentation_metadata(self, run):
        run.return_value = "INSTRUMENTATION_RESULT: research=" + json.dumps(self.raw) + "\nINSTRUMENTATION_CODE: -1\n"
        self.assertEqual(collect("adb", "phone", 100, 40, 10, "f"*64), self.raw)
        self.assertIn("phone", run.call_args.args[0])
        with self.assertRaises(ValueError):
            collect("adb", "phone", 100, 40, 10, "0"*64)
        with self.assertRaises(ValueError):
            collect("adb", "phone", 100, 40, 10, "f"*64, specialized=True)
        special = self.raw | {"specialized_debug": True}
        run.return_value = "INSTRUMENTATION_RESULT: research=" + json.dumps(special) + "\nINSTRUMENTATION_CODE: -1\n"
        self.assertEqual(collect("adb", "phone", 100, 40, 10, "f"*64, specialized=True), special)
        with self.assertRaises(ValueError):
            collect("adb", "phone", 100, 40, 10, "f"*64, specialized=False)
        run.return_value = "INSTRUMENTATION_FAILED"
        with self.assertRaises(ValueError):
            collect("adb", "phone", 100, 40, 10, "f"*64)


@patch("tools.benchmark_android_research.reference_hashes")
@patch("tools.benchmark_android_research.subprocess.check_output")
def test_parity_requires_both_digests_and_original_seed(run, reference):
    import pytest
    manifest = "edd3db2dc2dffe42ed4b3cb6244d2a65c8987eb505223dfd6ad8e6e1d52dee1f"
    expected = dict(ticks=10000, xy_sha256="a"*64, events_sha256="b"*64)
    reference.return_value = expected
    raw = dict(warmup_ms=100, duration_ms=40, batch_ms=10, manifest_sha256=manifest)
    with pytest.raises(ValueError):
        collect("adb", "phone", 100, 40, 10, "0"*64, parity=True)
    run.assert_not_called()
    for invalid in (None, expected | {"ticks": 9}, expected | {"xy_sha256": "c"*64},
                    expected | {"events_sha256": "d"*64}):
        run.return_value = "INSTRUMENTATION_RESULT: research=" + json.dumps(raw | {"parity": invalid}) + "\nINSTRUMENTATION_CODE: -1\n"
        with pytest.raises(ValueError):
            collect("adb", "phone", 100, 40, 10, manifest, parity=True)
    run.return_value = "INSTRUMENTATION_RESULT: research=" + json.dumps(raw | {"parity": expected}) + "\nINSTRUMENTATION_CODE: -1\n"
    assert collect("adb", "phone", 100, 40, 10, manifest, parity=True)["parity"] == expected
    assert "parity" in run.call_args.args[0]


@patch("tools.benchmark_android_research.learning_reference")
@patch("tools.benchmark_android_research.subprocess.check_output")
def test_learning_checks_training_and_behavior(run, reference):
    import pytest
    manifest = "d9cf4eda04e115dedf46e5f01ab5bb7588f4f6b485e6e57a5d5eb242a9e1230b"
    reference.return_value = dict(training=dict(km="a", pose="b", counts="c"), pdm=219, delta_um=-116.)
    raw = dict(warmup_ms=100, duration_ms=40, batch_ms=10, manifest_sha256="f"*64,
               specialized_debug=True, training_manifest_sha256=manifest, learning=reference.return_value,
               learning_timing=dict(actuation_active=True, ticks=38000, batch_ms=10,
                                    training_ns=1800, probe_ns=2000, latency_ns=[1]*3800))
    with pytest.raises(ValueError):
        collect("adb", "phone", 100, 40, 10, "f"*64, specialized=False, learning=True)
    run.assert_not_called()
    for change in (dict(training_manifest_sha256="a"*64), dict(specialized_debug=False),
                   dict(learning=None), dict(learning=raw["learning"] | {"pdm": 218}),
                   dict(learning=raw["learning"] | {"training": {"counts": "wrong"}})):
        run.return_value = "INSTRUMENTATION_RESULT: research=" + json.dumps(raw | change) + "\nINSTRUMENTATION_CODE: -1\n"
        with pytest.raises(ValueError):
            collect("adb", "phone", 100, 40, 10, "f"*64, learning=True)
    run.return_value = "INSTRUMENTATION_RESULT: research=" + json.dumps(raw) + "\nINSTRUMENTATION_CODE: -1\n"
    assert collect("adb", "phone", 100, 40, 10, "f"*64, learning=True) == raw
    assert "learning" in run.call_args.args[0]
    for digest in (None, "d"*64, "c"*63, 1):
        report = raw if digest is None else raw | {"learning_snapshot_sha256": digest}
        run.return_value = "INSTRUMENTATION_RESULT: research=" + json.dumps(report) + "\nINSTRUMENTATION_CODE: -1\n"
        with pytest.raises(ValueError, match="snapshot"):
            collect("adb", "phone", 100, 40, 10, "f"*64, learning=True, snapshot_sha256="c"*64)
    report = raw | {"learning_snapshot_sha256": "c"*64}
    run.return_value = "INSTRUMENTATION_RESULT: research=" + json.dumps(report) + "\nINSTRUMENTATION_CODE: -1\n"
    assert collect("adb", "phone", 100, 40, 10, "f"*64, learning=True, snapshot_sha256="c"*64) == report
    run.return_value = "INSTRUMENTATION_RESULT: research=" + json.dumps(raw) + "\nINSTRUMENTATION_CODE: -1\n"
    with pytest.raises(ValueError):
        collect("adb", "phone", 100, 40, 10, "f"*64, learning=True, actuation=False)
    assert collect("adb", "phone", 100, 40, 10, "f"*64, learning=True, actuation=True) == raw


def test_learning_timing_rejects_malformed_or_wrong_actuation():
    import pytest
    from tools.benchmark_android_research import summarize_learning
    sample = dict(actuation_active=True, ticks=38000, batch_ms=10,
                  training_ns=18_000_000_000, probe_ns=20_000_000_000,
                  latency_ns=[10_000_000]*3800)
    result = summarize_learning(sample, True)
    assert result["sim_s_per_wall_s"] == 1 and result["batch_ms_p95"] == 10
    for change in (dict(actuation_active=False), dict(actuation_active=1), dict(ticks=37000),
                   dict(training_ns=1), dict(probe_ns=0), dict(batch_ms=5), dict(latency_ns=[1])):
        with pytest.raises(ValueError):
            summarize_learning(sample | change, True)
    assert summarize_learning(sample | dict(actuation_active=False), False)["wall_s"] == 38


def test_continuous_dense_derivative_requires_observed_active_actuation():
    import pytest
    from tools.benchmark_android_research import summarize_learning
    timing = dict(actuation_active=True, ticks=38000, batch_ms=10,
                  training_ns=1800, probe_ns=2000, latency_ns=[1]*3800)
    dense = timing | dict(dense_derivative_active=True)
    assert summarize_learning(dense, True, True)["dense_derivative_active"] is True
    for bad in (timing, dense | dict(actuation_active=False),
                dense | dict(dense_derivative_active=1), dense | dict(dense_derivative_active=False)):
        with pytest.raises(ValueError):
            summarize_learning(bad, dense_derivative=True)
    with pytest.raises(ValueError):
        summarize_learning(dense, dense_derivative=False)


def test_tail_and_sustained_overruns_keep_input_order():
    from tools.benchmark_android_research import summarize_learning

    # Two rare stalls straddle the learning/probe boundary. Overall p95
    # and p99 are both below budget, even though one call exceeds 50 ms.
    values = [9_000_000] * 3800
    values[1798:1802] = [10_000_000, 50_000_000, 50_000_001, 10_000_000]
    raw = dict(schema=1, warmup_ms=10, duration_ms=38000, ticks=38010, batch_ms=10,
               wall_ns=sum(values), latency_ns=values)
    stats = summarize(raw)
    assert stats["batch_ms_p99"] == 9
    assert stats["batch_ms_max"] == 50.000001
    assert stats["over_batch_budget"] == 2
    assert stats["longest_over_budget_run"] == 2
    assert stats["over_50ms"] == 1
    learning = summarize_learning(dict(actuation_active=False, ticks=38000, batch_ms=10,
                                      training_ns=sum(values[:1800]), probe_ns=sum(values[1800:]),
                                      latency_ns=values))
    assert learning["longest_over_budget_run"] == 2
    assert learning["training_latency"]["longest_over_budget_run"] == 1
    assert learning["probe_latency"]["over_50ms"] == 1
    assert learning["training_latency"]["over_50ms"] == 0

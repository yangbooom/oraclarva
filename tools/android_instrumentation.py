"""Read exactly one successful ResearchBenchmark response from adb am instrument -w -r."""
import json
import math


def unique(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate JSON key")
    return row


def finite(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite instrumentation value")
    return result


def research_result(text):
    prefix = "INSTRUMENTATION_RESULT: research="
    lines = [s for s in text.splitlines() if s.startswith(("INSTRUMENTATION_RESULT:", "INSTRUMENTATION_CODE:",
                                                          "INSTRUMENTATION_FAILED", "INSTRUMENTATION_ABORTED"))]
    if len(lines) != 2 or not lines[0].startswith(prefix) or lines[1] != "INSTRUMENTATION_CODE: -1":
        raise ValueError("expected exactly one successful instrumentation result")
    row = json.loads(lines[0][len(prefix):], object_pairs_hook=unique, parse_float=finite, parse_constant=finite)
    if not isinstance(row, dict):
        raise ValueError("expected research JSON object")
    return row

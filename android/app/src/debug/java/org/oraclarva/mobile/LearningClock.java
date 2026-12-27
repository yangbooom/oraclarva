package org.oraclarva.mobile;

import java.util.Arrays;
import java.util.function.IntUnaryOperator;
import java.util.function.LongSupplier;

/** Debug-only timing. The caller supplies the monotonic clock and the owner-thread advance. */
public final class LearningClock {
    private static final int BATCH = 10, TRAIN = 18000, END = 38000;
    private final long[] latency = new long[END / BATCH];
    private long training, probe;

    private LearningClock() {}

    public static LearningClock measure(LongSupplier clock, IntUnaryOperator advance) {
        LearningClock result = new LearningClock();
        long start = clock.getAsLong(), boundary = start, previous = start;
        for (int i = 0; i < result.latency.length; i++) {
            long before = clock.getAsLong();
            int ticks = advance.applyAsInt(BATCH);
            long after = clock.getAsLong();
            if (ticks != (i+1)*BATCH) throw new IllegalStateException("continuous clock mismatch");
            if (before < previous || after <= before) throw new IllegalStateException("invalid elapsed time");
            result.latency[i] = after-before;
            if (ticks == TRAIN) boundary = after;
            previous = after;
        }
        long end = clock.getAsLong();
        if (end < previous) throw new IllegalStateException("clock moved backwards");
        result.training = boundary-start;
        result.probe = end-boundary;
        return result;
    }

    public String json(boolean active) {
        return "{\"actuation_active\":"+active+",\"ticks\":"+END+",\"batch_ms\":"+BATCH+
               ",\"training_ns\":"+training+",\"probe_ns\":"+probe+
               ",\"latency_ns\":"+Arrays.toString(latency)+"}";
    }
}

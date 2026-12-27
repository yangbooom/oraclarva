package org.oraclarva.mobile;

/** Synthetic counters only. No native library is loaded. */
final class LearningClockProbe {
    private long now;
    private int ticks;

    private int advance(int batch) {
        if (batch != 10) throw new AssertionError("batch");
        now += ticks < 18000 ? 99 : 199;
        return ticks += batch;
    }

    private static void reject(Runnable task) {
        try {
            task.run();
            throw new AssertionError("bad timing accepted");
        } catch (IllegalStateException expected) {
            // Each bad input must be rejected by the shared timer.
        }
    }

    public static void main(String[] args) {
        LearningClockProbe fake = new LearningClockProbe();
        LearningClock report = LearningClock.measure(() -> fake.now++, fake::advance);
        if (fake.ticks != 38000) throw new AssertionError("total");
        System.out.println(report.json(true));
        reject(() -> LearningClock.measure(() -> 0L, n -> n));
        for (int stop : new int[]{10, 18000, 18010, 38000}) {
            LearningClockProbe bad = new LearningClockProbe();
            reject(() -> LearningClock.measure(() -> bad.now++, n -> {
                int ticks = bad.advance(n);
                return ticks == stop ? ticks-1 : ticks;
            }));
        }
    }
}

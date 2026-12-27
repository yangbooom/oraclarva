package org.oraclarva.mobile;

import java.util.Arrays;
import java.util.concurrent.locks.LockSupport;

/** Host-only display sampler. Only the main thread ever owns or advances the animal. */
final class ResearchDisplayProbe {
    private final int batch;

    private ResearchDisplayProbe(int batch) {
        if (batch != 5 && batch != 10) throw new IllegalArgumentException("expected 5 or 10 ms");
        this.batch = batch;
    }
    private final double[] state = new double[69];
    private final float[] vertices = new float[1470];
    private long published;
    private volatile boolean stop;
    private volatile Throwable failure;
    private int frames, repeats, skipped, overBudget;
    private long[] age = new long[8192], cost = new long[8192];

    private synchronized void publish(double[] s, float[] v) {
        System.arraycopy(s, 0, state, 0, s.length);
        System.arraycopy(v, 0, vertices, 0, v.length);
        published = System.nanoTime();
    }

    private void display() {
        double[] s = new double[state.length];
        float[] v = new float[vertices.length];
        int previous = 0;
        long start = System.nanoTime(), slot = 1;
        while (!stop) {
            long due = start + slot*1000000000L/60;
            long now = System.nanoTime();
            if (now < due) {
                LockSupport.parkNanos(due-now);
                continue;
            }
            long stamp;
            synchronized (this) {
                System.arraycopy(state, 0, s, 0, s.length);
                System.arraycopy(vertices, 0, v, 0, v.length);
                stamp = published;
            }
            long read = System.nanoTime();
            long next = Math.max(slot+1, (read-start)*60/1000000000L+1);
            skipped += next-slot-1;
            slot = next;
            if (stamp == 0) continue;
            int ms = (int)s[1];
            if (ms < previous || ms > 38000 || ms%batch!=0 || ms!=s[1])
                throw new AssertionError("bad display clock");
            for (double x : s) if (!Double.isFinite(x)) throw new AssertionError("state");
            for (float x : v) if (!Float.isFinite(x)) throw new AssertionError("mesh");
            if (previous == ms) repeats++;
            previous = ms;
            if (frames == age.length) {
                age = Arrays.copyOf(age, frames*2);
                cost = Arrays.copyOf(cost, frames*2);
            }
            age[frames] = read-stamp;
            cost[frames++] = read-now;
            if (read-now > 10000000L) overBudget++;
            if (ms == 38000) return;
        }
    }

    private static native String profile(long handle);

    private void run(String path, boolean timing) throws Exception {
        if (timing) {
            NativeBridge.nativeResearchAvailable(); // Load the library before installing the clock.
            profile(0);
        }
        String training = null;
        long h = NativeBridge.nativeResearchCreateContinuous(path, -1);
        Thread reader = new Thread(() -> {
            try { display(); } catch (Throwable error) { failure = error; }
        }, "display");
        try {
            double[] s = new double[state.length];
            float[] v = new float[vertices.length];
            reader.start();
            long start = System.nanoTime();
            for (int ms=batch; ms<=38000; ms+=batch) {
                NativeBridge.nativeResearchAdvance(h, batch, s, v);
                if (s[1]!=ms || failure!=null) throw new AssertionError("producer", failure);
                publish(s, v);
                if (timing && ms == 18000) training = profile(h);
            }
            long elapsed = System.nanoTime()-start;
            if (timing) System.out.println("["+training+","+profile(h)+"]");
            reader.join(2000);
            if (reader.isAlive() || failure!=null || frames<2) throw new AssertionError("display",failure);
            Arrays.sort(age,0,frames);
            Arrays.sort(cost,0,frames);
            int p95 = (95*frames-1)/100;
            System.out.printf("{\"wall_ns\":%d,\"frames\":%d,\"repeats\":%d,\"skipped\":%d,"+
                "\"age_p95_ns\":%d,\"age_max_ns\":%d,\"read_p95_ns\":%d,\"read_max_ns\":%d,\"over_10ms\":%d}%n",
                elapsed,frames,repeats,skipped,age[p95],age[frames-1],cost[p95],cost[frames-1],overBudget);
            System.out.println(ResearchLearningParity.summarize(ResearchLearningParity.snapshot(h)));
        } finally {
            stop = true;
            LockSupport.unpark(reader);
            NativeBridge.nativeResearchDestroy(h);
        }
    }

    public static void main(String[] args) throws Exception {
        int batch = args.length > 1 ? Integer.parseInt(args[1]) : 5;
        new ResearchDisplayProbe(batch).run(args[0], args.length>2);
    }
}

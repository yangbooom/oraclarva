package org.oraclarva.mobile;

import java.nio.ByteBuffer;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HexFormat;

/** Serial single-ms and adaptive JNI calls. Always supply work, no GL or display pacing. */
final class ResearchLatencyProbe {
    static final int N = 38000;
    static final byte[][] expected = new byte[N][32];

    static byte[] trial(String path, int direction, boolean adaptive) throws Exception {
        double[] state = new double[69];
        float[] mesh = new float[1470];
        ByteBuffer frame = ByteBuffer.allocate(69*8 + 1470*4);
        MessageDigest all = MessageDigest.getInstance("SHA-256");
        MessageDigest one = MessageDigest.getInstance("SHA-256");
        byte[] current = new byte[32];
        int[] ticks = new int[N];
        long[] latency = new long[N];
        int count = 0, budget = 1, ms = 0;
        long h = NativeBridge.nativeResearchCreateContinuous(path, direction);
        try {
            while (ms < N) {
                int steps = Math.min(budget, N-ms);
                long start = System.nanoTime();
                NativeBridge.nativeResearchAdvance(h, steps, state, mesh);
                long elapsed = System.nanoTime()-start;
                ms += steps;
                if (state[1] != ms || elapsed <= 0) throw new AssertionError("clock");
                ticks[count] = steps;
                latency[count++] = elapsed;
                if (adaptive) budget = (int)Math.max(1L, Math.min(50L, steps*10_000_000L/elapsed));
                frame.clear();
                for (double x : state) frame.putDouble(x);
                for (float x : mesh) frame.putFloat(x);
                one.update(frame.array());
                one.digest(current, 0, current.length);
                if (adaptive) {
                    if (!Arrays.equals(current, expected[ms-1])) throw new AssertionError("frame "+ms);
                } else {
                    System.arraycopy(current, 0, expected[ms-1], 0, current.length);
                    all.update(frame.array());
                }
            }
            System.err.println("{\"adaptive\":"+adaptive+",\"ticks\":"+Arrays.toString(Arrays.copyOf(ticks,count))
                +",\"latency_ns\":"+Arrays.toString(Arrays.copyOf(latency,count))
                +",\"frames\":\""+(adaptive ? "matched" : HexFormat.of().formatHex(all.digest()))+"\"}");
            return NativeBridge.nativeContinuousSnapshot(h);
        } finally {
            NativeBridge.nativeResearchDestroy(h);
        }
    }

    public static void main(String[] args) throws Exception {
        byte[] single = trial(args[0], Integer.parseInt(args[1]), false);
        byte[] adaptive = trial(args[0], Integer.parseInt(args[1]), true);
        if (!Arrays.equals(single, adaptive)) throw new AssertionError("snapshot mismatch");
        System.out.write(single);
    }
}

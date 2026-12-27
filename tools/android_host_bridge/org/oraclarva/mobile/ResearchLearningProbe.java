package org.oraclarva.mobile;

final class ResearchLearningProbe {
    public static void main(String[] args) {
        long h = NativeBridge.nativeResearchCreateContinuous(args[0], -1);
        try {
            double[] state = new double[69];
            float[] vertices = new float[1470];
            // Replay the renderer's adaptive 10 ms JNI budget at nominal 60 Hz.
            // No sleeping, GL drawing or Android scheduler overhead is included.
            int budget = 1, calls = 0, over = 0, missed = 0;
            long[] ns = new long[38000];
            long total = 0, slots = 0;
            double accumulator = 0;
            for (int ms=0; ms<38000;) {
                accumulator += 1.0/60;
                int ticks = Math.min(38000-ms, Math.min(budget, (int)(accumulator/.001)));
                long start = System.nanoTime();
                NativeBridge.nativeResearchAdvance(h, ticks, state, vertices);
                long cost = Math.max(1, System.nanoTime()-start);
                ms += ticks;
                if (state[1]!=ms) throw new AssertionError("wrong adaptive clock");
                ns[calls++] = cost;
                total += cost;
                slots += (cost*60+999999999L)/1000000000L;
                if (cost>10000000L) over++;
                if (cost*60>1000000000L) missed++;
                budget = Math.max(1, Math.min(50, (int)(ticks*10000000L/cost)));
                accumulator = Math.min(.001, accumulator-ticks*.001);
            }
            java.util.Arrays.sort(ns, 0, calls);
            System.out.println("{\"calls\":"+calls+",\"jni_ns\":"+total+
                ",\"p50_ns\":"+ns[(calls-1)/2]+",\"p95_ns\":"+ns[(95*calls-1)/100]+
                ",\"over_10ms\":"+over+",\"over_frame\":"+missed+
                ",\"nominal_60hz_slots\":"+slots+"}");
            if (state[1]!=38000) throw new AssertionError("wrong trial clock");
            byte[] raw = ResearchLearningParity.snapshot(h);
            System.out.println(ResearchLearningParity.summarize(raw));
            raw[2*222*48*8] ^= 1;
            try {
                ResearchLearningParity.summarize(raw);
                throw new AssertionError("changed frozen weight was accepted");
            } catch (IllegalStateException expected) {
                if (!expected.getMessage().contains("weight")) throw expected;
            }
        } finally {
            NativeBridge.nativeResearchDestroy(h);
        }
    }
}

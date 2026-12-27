package org.oraclarva.mobile;

import java.io.DataOutputStream;
import java.lang.management.ManagementFactory;
import java.nio.ByteBuffer;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

/** Two independent handles in one native library. Never share a handle or frame buffer. */
final class ResearchConcurrentProbe {
    record Result(byte[] snapshot, String hash, long[] start, long[] end, long cpu, long thread) {}

    static Result trial(String path, int sign, CyclicBarrier barrier) throws Exception {
        var timer = ManagementFactory.getThreadMXBean();
        long id = Thread.currentThread().getId();
        double[] state = new double[69];
        float[] mesh = new float[1470];
        var bytes = ByteBuffer.allocate(69*8 + 1470*4);
        var hash = MessageDigest.getInstance("SHA-256");
        long[] start = new long[38000], end = new long[38000];
        long h = NativeBridge.nativeResearchCreateContinuous(path, sign);
        try {
            if (barrier != null) barrier.await(30, TimeUnit.SECONDS);
            long before = timer.getCurrentThreadCpuTime();
            for (int i=0; i<38000; i++) {
                start[i] = System.nanoTime();
                NativeBridge.nativeResearchAdvance(h, 1, state, mesh);
                end[i] = System.nanoTime();
                if (state[1] != i+1) throw new AssertionError("clock");
                bytes.clear();
                for (double x : state) bytes.putDouble(x);
                for (float x : mesh) bytes.putFloat(x);
                hash.update(bytes.array());
            }
            long cpu = timer.getCurrentThreadCpuTime() - before;
            return new Result(NativeBridge.nativeContinuousSnapshot(h), HexFormat.of().formatHex(hash.digest()),
                              start, end, cpu, id);
        } finally {
            NativeBridge.nativeResearchDestroy(h);
        }
    }

    public static void main(String[] args) throws Exception {
        var timer = ManagementFactory.getThreadMXBean();
        if (!timer.isThreadCpuTimeEnabled()) timer.setThreadCpuTimeEnabled(true);
        var pool = Executors.newFixedThreadPool(2);
        var barrier = new CyclicBarrier(2);
        Result p, n;
        try {
            var first = pool.submit(() -> trial(args[0], 1, barrier));
            var second = pool.submit(() -> trial(args[0], -1, barrier));
            p = first.get();
            n = second.get();
        } finally {
            pool.shutdownNow();
        }
        long wall = Math.max(p.end[37999],n.end[37999]) - Math.min(p.start[0],n.start[0]);
        long overlap = 0;
        for (int i=0,j=0; i<38000 && j<38000;) {
            overlap += Math.max(0,Math.min(p.end[i],n.end[j])-Math.max(p.start[i],n.start[j]));
            if (p.end[i] <= n.end[j]) i++; else j++;
        }
        if (p.thread == n.thread || overlap <= 0 || p.cpu+n.cpu <= wall || p.hash.equals(n.hash))
            throw new AssertionError("no evidence of independent parallel execution");
        Result serial = trial(args[0], -1, null);
        if (!n.hash.equals(serial.hash) || !Arrays.equals(n.snapshot,serial.snapshot))
            throw new AssertionError("negative gradient serial mismatch");
        System.err.println("{\"positive\":\""+p.hash+"\",\"negative\":\""+n.hash+"\",\"threads\":["+
            p.thread+","+n.thread+"],\"wall_ns\":"+wall+",\"overlap_ns\":"+overlap+
            ",\"cpu_ns\":["+p.cpu+","+n.cpu+"],\"serial_negative_exact\":true}");
        var output = new DataOutputStream(System.out);
        output.write(p.snapshot);
        output.write(n.snapshot);
        output.flush();
    }
}

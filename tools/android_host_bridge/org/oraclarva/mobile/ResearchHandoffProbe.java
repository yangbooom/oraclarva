package org.oraclarva.mobile;

import java.nio.ByteBuffer;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.concurrent.Executors;

/** Live handles may overlap. Future.get transfers ownership before any new JNI access. */
final class ResearchHandoffProbe {
    public static void main(String[] args) throws Exception {
        var worker = Executors.newSingleThreadExecutor();
        double[] state = new double[69], other = new double[69];
        float[] mesh = new float[1470], otherMesh = new float[1470];
        var frame = ByteBuffer.allocate(69*8 + 1470*4);
        var hash = MessageDigest.getInstance("SHA-256");
        long live = 0, retired = 0;
        try {
            live = worker.submit(() -> NativeBridge.nativeResearchCreateContinuous(args[0], 1)).get();
            retired = NativeBridge.nativeResearchCreateContinuous(args[0], 1);
            final long first = live, second = retired;
            for (int ms = 0; ms < 38000; ms++) {
                if (ms == 137) {
                    worker.submit(() -> NativeBridge.nativeResearchAdvance(first,1,state,mesh)).get();
                } else {
                    NativeBridge.nativeResearchAdvance(first,1,state,mesh);
                }
                if (state[1] != ms+1) throw new AssertionError("clock");
                frame.clear();
                for (double x : state) frame.putDouble(x);
                for (float x : mesh) frame.putFloat(x);
                hash.update(frame.array());
                if (ms == 256) {
                    // Catch the other body up using different batch sizes.
                    for (int left = 257; left > 0; left -= 50)
                        NativeBridge.nativeResearchAdvance(second, Math.min(50,left), other, otherMesh);
                    if (!Arrays.equals(state,other) || !Arrays.equals(mesh,otherMesh))
                        throw new AssertionError("independent handle diverged");
                    worker.submit(() -> NativeBridge.nativeResearchDestroy(second)).get();
                    retired = 0;
                }
                if (ms == 18000) {
                    // Cancellation before integration must not release the live workspace.
                    worker.submit(() -> {
                        long cancelled = NativeBridge.nativeResearchCreateContinuous(args[0], -1);
                        NativeBridge.nativeResearchDestroy(cancelled);
                    }).get();
                }
            }
            System.err.println(HexFormat.of().formatHex(hash.digest()));
            System.out.write(NativeBridge.nativeContinuousSnapshot(first));
        } finally {
            if (retired != 0) NativeBridge.nativeResearchDestroy(retired);
            if (live != 0) NativeBridge.nativeResearchDestroy(live);
            worker.shutdown();
        }
    }
}

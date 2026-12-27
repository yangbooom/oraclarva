package org.oraclarva.mobile;

import java.io.DataOutputStream;

/** Construct and dispose actual research handles. No stepping or training. */
public final class ResearchLoadProbe {
    public static void main(String[] args) throws Exception {
        if (!NativeBridge.nativeResearchAvailable()) throw new IllegalStateException();
        long[][] samples = new long[3][20];
        DataOutputStream out = new DataOutputStream(System.out);
        for (int i = 0; i < 201; i++) {
            NativeBridge.nativeResearchProfile(0, samples[0]);
            long start = System.nanoTime();
            long handle = NativeBridge.nativeResearchCreate(args[0]);
            long created = System.nanoTime();
            if (handle == 0) throw new IllegalStateException();
            long release;
            try {
                NativeBridge.nativeResearchProfile(handle, samples[1]);
            } finally {
                release = System.nanoTime();
                NativeBridge.nativeResearchDestroy(handle);
            }
            long closed = System.nanoTime();
            NativeBridge.nativeResearchProfile(0, samples[2]);
            out.writeLong(created - start);
            out.writeLong(closed - release);
            for (long[] row : samples) {
                for (long value : row) out.writeLong(value);
            }
        }
        out.flush();
    }
}

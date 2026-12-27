package org.oraclarva.mobile;

import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

final class ResearchTouchProbe {
    public static void main(String[] args) throws Exception {
        if (!NativeBridge.nativeResearchAvailable()) throw new AssertionError("missing MuJoCo");
        long h = NativeBridge.nativeResearchCreateTouch(args[0],Files.readAllBytes(Path.of(args[1])));
        if (h == 0) throw new AssertionError("failed to load touch inputs");
        try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(System.out))) {
            double[] state = new double[69];
            float[] mesh = new float[210*7];
            for (int i=0; i<40000; ++i) {
                NativeBridge.nativeResearchAdvance(h,1,state,mesh);
                if (state[1] != i+1 || state[2] != (i+1)*.001) throw new AssertionError("clock drift");
                if (i==11999 || i==12000 || i==12001 || i==12499 || i==39999) {
                    double[] before = state.clone();
                    NativeBridge.nativeResearchAdvance(h,0,state,mesh);
                    if (!Arrays.equals(before,state)) throw new AssertionError("pause drift");
                }
                for (float x : mesh) if (!Float.isFinite(x)) throw new AssertionError("mesh");
                for (double x : state) out.writeDouble(x);
            }
            try {
                NativeBridge.nativeResearchAdvance(h,1,state,mesh);
                throw new AssertionError("trial overrun accepted");
            } catch (IllegalStateException expected) {
                if (!expected.getMessage().contains("exceeds trial")) throw expected;
            }
        } finally {
            NativeBridge.nativeResearchDestroy(h);
        }
    }
}

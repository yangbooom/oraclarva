package org.oraclarva.mobile;

import java.util.Arrays;
final class ResearchContinuousProbe {
    public static void main(String[] args) throws Exception {
        long h = NativeBridge.nativeResearchCreateContinuous(args[0],Integer.parseInt(args[1]));
        if (h==0) throw new AssertionError();
        try {
            double[] state = new double[69];
            float[] mesh = new float[210*7];
            for (int ms=0; ms<38000; ++ms) {
                NativeBridge.nativeResearchAdvance(h,1,state,mesh);
                int t = ms%6000;
                int phase = ms>=18000 ? 2 : (t<2000 ? 0 : (t>=3000 && t<5000 ? 1 : 2));
                if (state[1]!=ms+1 || state[20]!=phase || state[2]!=(ms+1)*.001)
                    throw new AssertionError("clock or sensory input mismatch");
                if (ms<17999 && (state[17]!=.5 || state[18]!=.5)) throw new AssertionError("early field");
                for (float value : mesh) if (!Float.isFinite(value)) throw new AssertionError("mesh");
                if (ms==17998 || ms==17999 || ms==18000 || ms==37999) {
                    double[] before = state.clone();
                    NativeBridge.nativeResearchAdvance(h,0,state,mesh);
                    if (!Arrays.equals(before,state)) throw new AssertionError("pause drift");
                }
            }
            System.out.write(NativeBridge.nativeContinuousSnapshot(h));
        } finally {
            NativeBridge.nativeResearchDestroy(h);
        }
    }
}

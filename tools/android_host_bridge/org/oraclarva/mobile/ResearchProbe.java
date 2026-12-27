package org.oraclarva.mobile;

final class ResearchProbe {
    public static void main(String[] args) {
        if (!NativeBridge.nativeResearchAvailable()) throw new AssertionError();
        // No training is run. Reject both invalid direction and a uniform-only bundle.
        for (int direction : new int[]{0, 1, -1}) {
            try {
                long invalid = NativeBridge.nativeResearchCreateConditioned(args[0],direction,false);
                NativeBridge.nativeResearchDestroy(invalid);
                throw new AssertionError("invalid training request accepted");
            } catch (IllegalStateException expected) {
                String reason = direction==0 ? "gradient" : "conditioning header";
                if (!expected.getMessage().contains(reason)) throw expected;
            }
        }
        long h = NativeBridge.nativeResearchCreate(args[0]);
        try {
            double[] state = new double[69];
            float[] vertices = new float[210*7];
            NativeBridge.nativeResearchAdvance(h,0,state,vertices);
            if (state[1] != 0) throw new AssertionError();
            NativeBridge.nativeResearchAdvance(h,1,state,vertices);
            if (state[1] != 1 || state[2] != .001) throw new AssertionError();
            for (int k=0; k<39; ++k) {
                double mean = 0;
                for (int side=0; side<16; ++side) mean += vertices[(k/3*16+side)*7+k%3]/16.;
                if (Math.abs(mean-state[30+k]) > .0001) throw new AssertionError("mesh center drift");
                System.out.println(state[30+k]*1e-6);
            }
            double[] before = state.clone();
            NativeBridge.nativeResearchAdvance(h,0,state,vertices);
            if (!java.util.Arrays.equals(before,state)) throw new AssertionError("pause drift");
        } finally {
            NativeBridge.nativeResearchDestroy(h);
        }
    }
}

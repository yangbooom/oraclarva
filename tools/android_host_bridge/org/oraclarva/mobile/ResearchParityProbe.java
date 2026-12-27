package org.oraclarva.mobile;

final class ResearchParityProbe {
    public static void main(String[] args) {
        ResearchParity parity = new ResearchParity();
        double[] state = new double[69];
        float[] mesh = new float[1470];
        long handle = NativeBridge.nativeResearchCreate(args[0]);
        try {
            for(int i=0;i<10000;i++) {
                NativeBridge.nativeResearchAdvance(handle,1,state,mesh);
                parity.accept(state);
            }
            for(String hash : parity.finish()) System.out.println(hash);
        } finally {
            NativeBridge.nativeResearchDestroy(handle);
        }
    }
}

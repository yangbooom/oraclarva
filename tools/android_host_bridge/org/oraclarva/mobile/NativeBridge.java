package org.oraclarva.mobile;

final class NativeBridge {
    static {
        System.loadLibrary("oraclarva_android");
    }

    private NativeBridge() {}

    static native boolean nativeResearchAvailable();
    static native long nativeResearchCreate(String path);
    static native long nativeResearchCreateContinuous(String path, int direction);
    static native void nativeResearchProfile(long handle, long[] stats);
    static native byte[] nativeContinuousSnapshot(long handle);
    static native long nativeResearchCreateTouch(String path, byte[] config);
    static native long nativeResearchCreateConditioned(String path, int direction, boolean odorB);
    static native void nativeResearchAdvance(long handle, int steps, double[] state, float[] vertices);
    static native void nativeResearchDestroy(long handle);
    static native int[] nativeOdorProbe(String graph, String channels, double[] samples);
    static native int[] nativeBrainProbe(String graphPath);
    static native long nativeCreate(String repeatFixturePath, String spatialFixturePath);
    static native void nativeDestroy(long handle);
    static native void nativeReset(long handle);
    static native int nativeAdvance(
            long handle,
            double posteriorTouchIntensity,
            boolean lightEnabled,
            double originXM,
            double originYM,
            double originZM,
            double valueAtOriginWM2,
            double gradientXWM3,
            double gradientYWM3,
            double gradientZWM3,
            double temporalRateWM2S,
            double lowerBoundWM2,
            double upperBoundWM2,
            int steps);
    static native int[] nativeRenderCounts(long handle);
    static native int nativeReadFrame(
            long handle,
            double[] stateValues,
            float[] renderVertices,
            int[] renderIndices);
}

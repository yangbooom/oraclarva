package org.oraclarva.mobile;

final class BrainProbe {
    public static void main(String[] args) {
        int[] counts;
        if (args.length == 1) {
            counts = NativeBridge.nativeBrainProbe(args[0]);
        } else {
            double[] samples = new double[args.length - 2];
            for (int i = 0; i < samples.length; ++i) samples[i] = Double.parseDouble(args[i + 2]);
            counts = NativeBridge.nativeOdorProbe(args[0], args[1], samples);
        }
        for (int count : counts) {
            System.out.println(count);
        }
    }
}

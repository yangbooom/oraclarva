package org.oraclarva.mobile;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/** Two independently linked host JNI kernels, one caller. Alternate who advances first. */
final class IndexedShort {
    private static native long liveOpen(String directory, int sign);
    private static native void liveAdvance(long handle, int ticks, double[] state, float[] mesh);
    private static native void liveClose(long handle);

    public static void main(String[] args) throws Exception {
        System.loadLibrary("oraclarva_android");
        System.loadLibrary("oraclarva_indexed");
        System.load(Path.of(args[0]).toAbsolutePath().toString());
        File cache = new File(args[1]);
        File source = new File("data/local/conditioning98/android-dual/seed0").getAbsoluteFile();
        byte[] graph = Files.readAllBytes(Path.of("data/local/indexed-playback-assets/indexed98/A.olb"));
        File directory = Files.createTempDirectory(cache.toPath(),"short").toFile();
        IndexedProbe.prepareLive(source,directory,true,"A+",graph);
        int ticks = 2000;
        var frames = ByteBuffer.allocate(71*8*ticks).order(ByteOrder.LITTLE_ENDIAN);
        var a = new double[71];
        var b = new double[71];
        var x = new float[1470];
        var y = new float[1470];
        for (int trial=0; trial<3; trial++) {
            long ref = IndexedProbe.openVerified(source, cache,"A+",graph,true,1);
            long test = 0;
            try {
                test = liveOpen(directory.getAbsolutePath(),1);
                if (ref==0 || test==0) throw new AssertionError("open failed");
                frames.clear();
                for (int t=0; t<ticks; t++) {
                    boolean ab = (t+trial)%2==0;
                    long start = System.nanoTime();
                    if (ab) IndexedProbe.liveAdvance(ref,1,a,x);
                    else liveAdvance(test,1,b,y);
                    long middle = System.nanoTime();
                    if (ab) liveAdvance(test,1,b,y);
                    else IndexedProbe.liveAdvance(ref,1,a,x);
                    long end = System.nanoTime();
                    if (!Arrays.equals(a,b) || !Arrays.equals(x,y) || a[1]!=t+1)
                        throw new AssertionError("changed state or mesh at "+t);
                    for (double value : b) frames.putDouble(value);
                    System.out.println(trial+","+t+","+(ab?middle-start:end-middle)+","+(ab?end-middle:middle-start));
                }
                Files.write(cache.toPath().resolve("frames"+trial+".bin"), frames.array());
            } finally {
                if (test!=0) liveClose(test);
                if (ref!=0) IndexedProbe.liveClose(ref);
            }
        }
    }
}

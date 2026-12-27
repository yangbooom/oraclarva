package org.oraclarva.mobile;

import java.io.File;

/** Private native owner for a verified square graph. Never alias an IndexedProbe handle. */
final class SquareLive implements AutoCloseable {
    private static native long create(String directory, int odor);
    private static native void step(long handle, int ticks, double[] state, float[] mesh);
    private static native void destroy(long handle);

    private long handle;

    SquareLive(File root, String key, String odor) throws Exception {
        int id;
        switch (odor) {
            case "A": id=0; break;
            case "B": id=1; break;
            case "blank": id=2; break;
            default: throw new IllegalArgumentException("invalid square stimulus");
        }
        System.loadLibrary("oraclarva_indexed");
        try (SquareBundle bundle = SquareBundle.open(new File(root,"square98-v1.zip"),root,key)) {
            handle = create(bundle.directory.toString(),id);
            if (handle==0) throw new IllegalStateException("square display initialization failed");
        } catch (Throwable error) {
            close();
            throw error;
        }
    }

    synchronized void advance(int ticks, double[] state, float[] mesh) {
        if (handle==0) throw new IllegalStateException("square display closed");
        step(handle,ticks,state,mesh);
    }

    @Override public synchronized void close() {
        if (handle!=0) {
            destroy(handle);
            handle=0;
        }
    }
}

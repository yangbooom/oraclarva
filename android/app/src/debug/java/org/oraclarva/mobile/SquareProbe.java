package org.oraclarva.mobile;

import java.io.File;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

/** Instrumentation only. The JNI callback reuses one row block. No GL session or replay. */
final class SquareProbe {
    private final MessageDigest prefix, trace, counts;
    private int tick;
    private native void readout(String directory, int odor, byte[] totals);

    SquareProbe() throws NoSuchAlgorithmException {
        prefix = MessageDigest.getInstance("SHA-256");
        trace = MessageDigest.getInstance("SHA-256");
        counts = MessageDigest.getInstance("SHA-256");
    }

    void append(int ms, byte[] block) {
        if (ms!=tick || tick>=11000 || block.length!=(46+3066)*8)
            throw new IllegalStateException("invalid square record");
        if (ms<1000) prefix.update(block);
        trace.update(block,0,46*8);
        tick++;
    }

    String[] finish(byte[] sums) {
        if (tick!=11000 || sums.length!=3066*8) throw new IllegalStateException("incomplete square trial");
        tick++;
        return new String[]{SquareBundle.hex(prefix.digest()), SquareBundle.hex(trace.digest()),
                            SquareBundle.hex(counts.digest(sums))};
    }

    static String[] measure(File root, String key, String odor) throws Exception {
        int id;
        switch (odor) {
            case "A": id=0; break;
            case "B": id=1; break;
            case "blank": id=2; break;
            default: throw new IllegalArgumentException("invalid square stimulus");
        }
        System.loadLibrary("oraclarva_indexed");
        try (SquareBundle bundle = SquareBundle.open(new File(root,"square98-v1.zip"),root,key)) {
            SquareProbe probe = new SquareProbe();
            byte[] sums = new byte[3066*8];
            probe.readout(bundle.directory.toString(),id,sums);
            String[] hashes = probe.finish(sums);
            if (!hashes[0].equals(bundle.expectedPrefix))
                throw new IllegalStateException("square pre-stimulus divergence");
            return hashes;
        }
    }
}

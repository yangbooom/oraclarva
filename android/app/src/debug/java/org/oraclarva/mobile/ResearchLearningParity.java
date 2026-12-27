package org.oraclarva.mobile;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

/** Only summary hashes and scalar observations leave the debug instrument. */
public final class ResearchLearningParity {
    public static native boolean denseDerivativeActive(long handle);
    public static native boolean actuationActive(long handle);
    public static native byte[] snapshot(long handle);
    private static final int K = 222*48*8, COUNTS = 3066*8, POSE = 39*8;

    private static String hash(byte[] raw, int offset, int size) {
        try {
            MessageDigest sha = MessageDigest.getInstance("SHA-256");
            sha.update(raw, offset, size);
            StringBuilder out = new StringBuilder(64);
            for (byte value : sha.digest()) {
                out.append(Character.forDigit((value & 255) >>> 4, 16));
                out.append(Character.forDigit(value & 15, 16));
            }
            return out.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    // For repeat-run comparisons after summarize() validates the sample.
    public static String snapshotDigest(byte[] raw) {
        return hash(raw, 0, raw.length);
    }

    private static double meanY(ByteBuffer b, int offset) {
        // The saved reference uses Python 3.14 sum on ordered binary64 values.
        double sum = 0, correction = 0;
        for (int i=0; i<39; i++) {
            double value = b.getDouble(offset+8*i);
            if (!Double.isFinite(value)) throw new IllegalStateException("nonfinite posture");
            if (i%3 == 1) {
                double total = sum + value;
                correction += Math.abs(sum) >= Math.abs(value)
                    ? (sum-total)+value : (value-total)+sum;
                sum = total;
            }
        }
        return (sum+correction)/13;
    }

    public static String summarize(byte[] raw) { return summarize(raw, -1); }

    public static String summarize(byte[] raw, int sign) {
        if (sign != -1 && sign != 1) throw new IllegalArgumentException("invalid Y direction");
        if (raw.length != 3*K + COUNTS + 2*POSE + 16) throw new IllegalStateException("wrong snapshot size");
        ByteBuffer b = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        int changed = 0;
        for (int i=0; i<K; i+=8) {
            double original=b.getDouble(i), frozen=b.getDouble(K+i);
            if (!Double.isFinite(original) || !Double.isFinite(frozen) || frozen<0 || frozen>original ||
                b.getLong(K+i)!=b.getLong(2*K+i)) throw new IllegalStateException("invalid learned weight");
            if (original!=frozen) changed++;
        }
        for (int i=0; i<COUNTS; i+=8)
            if (b.getLong(3*K+i)<0) throw new IllegalStateException("negative firing count");
        double start=meanY(b,3*K+COUNTS), end=meanY(b,3*K+COUNTS+POSE);
        long pdm=b.getLong(raw.length-16);
        if (pdm<0 || b.getLong(raw.length-8)!=380000) throw new IllegalStateException("invalid probe clock");
        return "{\"seed\":0,\"group\":\"A+\",\"learn\":true,\"sign\":"+sign+",\"changed\":"+changed+
            ",\"training\":{\"km\":\""+hash(raw,K,K)+"\",\"counts\":\""+hash(raw,3*K,COUNTS)+
            "\",\"pose\":\""+hash(raw,3*K+COUNTS,POSE)+"\"},\"start_um\":"+(start*1e6)+
            ",\"delta_um\":"+((end-start)*1e6)+",\"pdm\":"+pdm+"}";
    }
}

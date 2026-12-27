package org.oraclarva.mobile;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.Arrays;

/** Debug fixed-weight retrieval only. The main application's brain never changes RNG modes. */
public final class IndexedProbe {
    private static native long liveOpen(String directory, int sign);
    static native void liveAdvance(long handle, int ticks, double[] state, float[] mesh);
    static native void liveClose(long handle);

    static long openVerified(File source, File cache, String group, byte[] graph,
                             boolean odorB, int sign) throws Exception {
        System.loadLibrary("oraclarva_indexed");
        File out = Files.createTempDirectory(cache.toPath(),"indexed-live").toFile();
        long handle = 0;
        try {
            try {
                prepareLive(source,out,odorB,group,graph);
                handle = liveOpen(out.getAbsolutePath(),sign);
            } finally {
                File[] files = out.listFiles();
                if (files!=null) for (File file : files) Files.delete(file.toPath());
                Files.delete(out.toPath());
            }
            return handle;
        } catch (Exception error) {
            if (handle!=0) liveClose(handle);
            throw error;
        }
    }

    // Same 69 little-endian fields as IndexedLiveHost plus two uint8 deltas per tick.
    static final class LiveDigest {
        private final MessageDigest frames, sides;
        private final ByteBuffer row = ByteBuffer.allocate(69*8).order(ByteOrder.LITTLE_ENDIAN);
        private int tick;
        private double left, right, union;

        LiveDigest() throws java.security.NoSuchAlgorithmException {
            frames = MessageDigest.getInstance("SHA-256");
            sides = MessageDigest.getInstance("SHA-256");
        }

        void append(double[] state) {
            if (state.length != 71 || tick >= 20000 || state[1] != tick+1 || state[2] != (tick+1)*.001)
                throw new IllegalStateException("invalid indexed display clock");
            double l = state[69]-left, r = state[70]-right;
            if ((l != 0 && l != 1) || (r != 0 && r != 1) || state[16]-union != Math.max(l,r))
                throw new IllegalStateException("invalid indexed cast counters");
            row.clear();
            for (int i=0; i<69; i++) {
                if (!Double.isFinite(state[i])) throw new IllegalStateException("nonfinite indexed state");
                row.putDouble(state[i]);
            }
            frames.update(row.array());
            sides.update((byte)l);
            sides.update((byte)r);
            left = state[69];
            right = state[70];
            union = state[16];
            tick++;
        }

        String finish() {
            if (tick != 20000) throw new IllegalStateException("incomplete indexed display");
            tick++;
            return hex(frames.digest()) + "/" + hex(sides.digest());
        }
    }

    // Independent display check. JNI positions are in micrometres, post-step.
    static final class OdorCheck {
        private final int sign;
        double leftMax, rightMax;

        OdorCheck(int sign) {
            if (sign != -1 && sign != 1) throw new IllegalArgumentException("bad odor direction");
            this.sign = sign;
        }

        private double error(double measured, double y) {
            double expected = Math.max(0., Math.min(1., .5 + sign*.005*y));
            double delta = Math.abs(measured-expected);
            if (!(measured >= 0 && measured <= 1 && delta <= 1e-12))
                throw new IllegalStateException("indexed display odor mismatch");
            return delta;
        }

        void append(double[] state) {
            double dx = state[33]-state[30], dy = state[34]-state[31];
            double length = Math.hypot(dx, dy);
            if (!(length >= 1e-6)) throw new IllegalStateException("invalid displayed head axis");
            double offset = 84.5*dx/length;
            leftMax = Math.max(leftMax, error(state[17], state[31]-offset));
            rightMax = Math.max(rightMax, error(state[18], state[31]+offset));
        }
    }

    static final class LiveResult {
        final String digest;
        final double leftMax, rightMax;
        LiveResult(String digest, OdorCheck check) {
            this.digest = digest;
            leftMax = check.leftMax;
            rightMax = check.rightMax;
        }
    }

    static LiveResult measureLive(File source, File cache, String group, byte[] graph, boolean odorB, int sign)
            throws Exception {
        LiveDigest digest = new LiveDigest();
        OdorCheck odor = new OdorCheck(sign);
        double[] state = new double[71];
        float[] mesh = new float[210*7];
        long handle = openVerified(source, cache, group, graph, odorB, sign);
        if (handle == 0) throw new IllegalStateException("missing indexed display handle");
        try {
            liveAdvance(handle, 0, state, mesh);
            if (state[1] != 0 || state[16] != 0 || state[69] != 0 || state[70] != 0)
                throw new IllegalStateException("nonempty indexed initial state");
            for (int i=0; i<20000; i++) {
                liveAdvance(handle, 1, state, mesh);
                digest.append(state);
                odor.append(state);
            }
            return new LiveResult(digest.finish(), odor);
        } finally {
            liveClose(handle);
        }
    }

    private static native void readout(String directory, int sign, double[] trace);
    private static final String[] FILES = {"axial","axial.bridge","axial.feedback","body.params",
        "body.xml","brain.olb","brain.orn","brain_b.orn","cast","cast.hold","cast.steer",
        "muscles.map","thoracic.lif","training.cfg","manifest.json"};

    private static String hex(byte[] bytes) {
        StringBuilder s = new StringBuilder();
        for (byte b : bytes) s.append(String.format(java.util.Locale.ROOT,"%02x",b & 255));
        return s.toString();
    }

    static String prepare(File source, File out, boolean odorB) throws Exception {
        MessageDigest all = MessageDigest.getInstance("SHA-256");
        MessageDigest sha = MessageDigest.getInstance("SHA-256");
        byte[] channels = null;
        for (String name : FILES) {
            File file = new File(source,name);
            if (!file.isFile() || !file.equals(file.getCanonicalFile()) || file.length() > 16000000)
                throw new IOException("invalid probe input "+name);
            byte[] bytes = Files.readAllBytes(file.toPath());
            all.update(sha.digest(bytes));
            if (name.equals(odorB ? "brain_b.orn" : "brain.orn")) channels = bytes;
            if (!name.endsWith(".orn") && !name.equals("training.cfg") && !name.equals("manifest.json"))
                Files.write(new File(out,name).toPath(),bytes);
        }
        if (!hex(all.digest()).equals("b0f47936189077c9db458b2342384ff8505c151ad3e86516706de0cbba8d20b0") || channels == null)
            throw new IOException("expected original seed 0 dual bundle");
        ByteBuffer b = ByteBuffer.wrap(channels).order(ByteOrder.LITTLE_ENDIAN);
        b.position(44);
        for (int side=0;side<2;side++) {
            if (b.getInt()!=3) throw new IOException("three receptors per side required");
            int start=b.position();
            int[] ids = {b.getInt(),b.getInt(),b.getInt()};
            Arrays.sort(ids);
            b.position(start);
            for (int id : ids) b.putInt(id);
        }
        Files.write(new File(out,"brain.orn").toPath(),channels);
        return hex(sha.digest(channels));
    }

    static String prepareLive(File source, File out, boolean odorB, String group, byte[] graph) throws Exception {
        if ("off".equals(group)) {
            if (graph != null) throw new IllegalArgumentException("unexpected graph for learning off");
            return prepare(source,out,odorB);
        }
        return preparePaired(source,out,odorB,group,graph);
    }

    static String preparePaired(File source, File out, boolean odorB, String group, byte[] graph) throws Exception {
        String expected;
        if ("A+".equals(group)) expected = "533d32c35aaac6c7ab41092f5471fa0ff03023b19125769f0362099892b234c3";
        else if ("B+".equals(group)) expected = "8f4ec01c65971f03043d9b24db29b032d7576c7347d95dc2d15bd11331bea747";
        else throw new IllegalArgumentException("unknown paired group");
        if (graph == null || graph.length != 1141752 ||
            !expected.equals(hex(MessageDigest.getInstance("SHA-256").digest(graph))))
            throw new IOException("wrong indexed paired graph");
        String channels = prepare(source,out,odorB);
        Files.write(new File(out,"brain.olb").toPath(),graph);
        return expected+"/"+channels;
    }

    public static String measure(File source, File cache, boolean odorB, int sign) throws Exception {
        return measure(source,cache,odorB,sign,null,null);
    }

    public static String measure(File source, File cache, boolean odorB, int sign,
                                 String group, byte[] graph) throws Exception {
        if ((group == null) != (graph == null)) throw new IllegalArgumentException("incomplete graph selection");
        System.loadLibrary("oraclarva_indexed");
        File out = Files.createTempDirectory(cache.toPath(),"indexed").toFile();
        try {
            String channels = group == null ? prepare(source,out,odorB) :
                prepareLive(source,out,odorB,group,graph);
            double[] trace = new double[20000*46];
            readout(out.getAbsolutePath(),sign,trace);
            MessageDigest sha = MessageDigest.getInstance("SHA-256");
            ByteBuffer block = ByteBuffer.allocate(100*46*8).order(ByteOrder.LITTLE_ENDIAN);
            for (double v : trace) {
                if (!Double.isFinite(v)) throw new IllegalStateException("invalid probe state");
                block.putDouble(v);
                if (!block.hasRemaining()) {
                    sha.update(block.array());
                    block.clear();
                }
            }
            return channels+"/"+hex(sha.digest());
        } finally {
            File[] files = out.listFiles();
            if (files!=null) for (File file : files) Files.delete(file.toPath());
            Files.delete(out.toPath());
        }
    }
}

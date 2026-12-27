package org.oraclarva.mobile;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import java.util.LinkedHashMap;

/** Debug-only independent training. No viewer instance or weights are modified. */
public final class MatchedTraining {
    private static native byte[] train(String directory, int seed, boolean rewardA, boolean second, boolean omit);

    private static native byte[] retain(String directory, int seed, boolean rewardA, boolean ab);

    private static final String[] STAGES = {"naive", "trained", "retained",
        "AB", "AB_retrained", "AB_no_sugar", "BA", "BA_retrained", "BA_no_sugar",
        "rest", "rest_retrained", "rest_no_sugar"};
    private static final int[] PARENTS = {0,0,1,2,3,3,2,6,6,2,9,9};

    static Map<String,String> stageDigests(byte[] raw) throws Exception {
        final int bytes = 222*48*8, stride = 16+bytes;
        if (raw == null || raw.length != STAGES.length*stride)
            throw new IOException("invalid retention size");
        ByteBuffer data = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        Map<String,Integer> offsets = new LinkedHashMap<>();
        for (int pos=0; pos<raw.length; pos+=stride) {
            int end = pos+16;
            while (end>pos && raw[end-1]==0) end--;
            String name = new String(raw, pos, end-pos, StandardCharsets.US_ASCII);
            if (offsets.put(name, pos+16) != null) throw new IOException("duplicate stage");
        }
        Map<String,String> hashes = new LinkedHashMap<>();
        MessageDigest hash = MessageDigest.getInstance("SHA-256");
        for (int i=0; i<STAGES.length; i++) {
            String name = STAGES[i];
            Integer start = offsets.get(name);
            if (start == null) throw new IOException("missing stage " + name);
            int parent = offsets.get(STAGES[PARENTS[i]]);
            for (int j=0; j<bytes; j+=8) {
                double w = data.getDouble(start+j);
                if (!Double.isFinite(w) || w<0 || w>data.getDouble(parent+j))
                    throw new IOException("invalid retention weight in " + name);
            }
            hash.update(raw, start, bytes);
            hashes.put(name, hex(hash.digest()));
        }
        return hashes;
    }

    static Map<String,String> retention(File root, String group, String order, int seed) throws Exception {
        if (!("A+".equals(group) || "B+".equals(group)) || !("AB".equals(order) || "BA".equals(order)))
            throw new IllegalArgumentException("invalid retention schedule");
        Path out = Files.createTempDirectory(root.toPath(), "retention-");
        try {
            prepare(new File(root, "conditioning98/seed"+seed), out, seed);
            System.loadLibrary("oraclarva_android");
            return stageDigests(retain(out.toString(), seed, group.equals("A+"), order.equals("AB")));
        } finally {
            Files.deleteIfExists(out.resolve("brain.olb"));
            Files.deleteIfExists(out.resolve("training.cfg"));
            Files.deleteIfExists(out);
        }
    }

    private static String digest(byte[] data) throws Exception {
        return hex(MessageDigest.getInstance("SHA-256").digest(data));
    }

    private static String hex(byte[] data) {
        StringBuilder out = new StringBuilder(64);
        for (byte b : data)
            out.append(String.format(java.util.Locale.ROOT, "%02x", b & 255));
        return out.toString();
    }

    private static final String[][] INPUTS = {
        {"ad2272c679818667920bc7c1cc80246f57e39243b88839e49b614789395b534b",
         "2ca2b2b7faf1a3070dae3c2228011b32dde6ea52760d10d467de39f8d090b442"},
        {"3c6994b3b83c207a9b4a288a34ab18291f4b6bac24d27fcaca038a6662d74560",
         "a8e27c58b214152d3af12bae2f32ffb85f04b5b33d1a529fc2eacd6f97d3b55d"},
        {"8a403626ab138a41934d2e4cb1335083a56e52181375109286dbefb6aafc3be4",
         "7feda892e90067de2b9172305cf95056d41d86f8bf4eb50e9b04eae28a69a0f3"},
        {"3b48ff8080889e24d4a159cd174e3f40f9a4fc6441449a6a84abf33c52592402",
         "2c7dff13a6bb1a66069f6fbd84290c64b834494210d38da7344cfe054796d08a"},
        {"9ae0cdbb24c7830f6ab6a30afec275e0f787108c2f8b83d1cb37972fe10e1d69",
         "b703841eac09438e8a7ca4a21ec1789b6e400aecdda7a3fd2619263a6f67186e"},
        {"ee0950ce3f3f26db2e711253eda34a5ea6467f716f979214ca954d2601a3ef11",
         "79825b3dfed183e80e85947424428ec35946a6ee98dbff0aeb0facdd3ee3093d"},
    };

    static void prepare(File source, Path out, int seed) throws Exception {
        if (seed < 0 || seed >= INPUTS.length) throw new IllegalArgumentException("invalid matched seed");
        String[] names = {"brain.olb", "training.cfg"};
        String[] hashes = INPUTS[seed];
        for (int i=0; i<names.length; i++) {
            File file = new File(source, names[i]);
            if (!file.isFile() || !file.equals(file.getCanonicalFile()) || file.length()>16777216)
                throw new IOException("invalid matched input");
            byte[] bytes = Files.readAllBytes(file.toPath());
            if (!hashes[i].equals(digest(bytes))) throw new IOException("unexpected " + names[i]);
            Files.write(out.resolve(names[i]), bytes);
        }
    }

    static String measure(File root, String group, String mode, int seed) throws Exception {
        if (!("A+".equals(group) || "B+".equals(group)) ||
            !("matched-first".equals(mode) || "matched-second".equals(mode) ||
              "omit-first".equals(mode) || "omit-second".equals(mode)))
            throw new IllegalArgumentException("invalid matched schedule");
        Path out = Files.createTempDirectory(root.toPath(), "matched-");
        try {
            prepare(new File(root, "conditioning98/seed"+seed), out, seed);
            System.loadLibrary("oraclarva_android");
            byte[] raw = train(out.toString(), seed, group.equals("A+"), mode.endsWith("second"), mode.startsWith("omit"));
            if (raw == null || raw.length != 222*48*8) throw new IOException("invalid KC matrix");
            ByteBuffer buffer = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
            while (buffer.hasRemaining()) {
                double value = buffer.getDouble();
                if (!Double.isFinite(value) || value < 0) throw new IOException("invalid KC weight");
            }
            return digest(raw);
        } finally {
            Files.deleteIfExists(out.resolve("brain.olb"));
            Files.deleteIfExists(out.resolve("training.cfg"));
            Files.deleteIfExists(out);
        }
    }
}

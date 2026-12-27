package org.oraclarva.mobile;

import java.io.File;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;

/** Host only. Exercise the app's original indexed readout with pre-baked paired weights. */
final class IndexedLearnedHost {
    public static void main(String[] args) throws Exception {
        if (args.length != 4 || !(args[0].equals("--run") || args[0].equals("--prepare")))
            throw new IllegalArgumentException("expected mode, source, cache, graph directory");
        System.loadLibrary("oraclarva_android");
        System.loadLibrary("oraclarva_indexed");
        Method readout = IndexedProbe.class.getDeclaredMethod("readout", String.class, int.class, double[].class);
        readout.setAccessible(true);
        MessageDigest sha = MessageDigest.getInstance("SHA-256");
        for (String group : new String[]{"A+","B+"}) {
            byte[] graph = Files.readAllBytes(Path.of(args[3], "0-1-"+group+".olb"));
            String hash = HexFormat.of().formatHex(sha.digest(graph));
            String expected = group.equals("A+")
                ? "533d32c35aaac6c7ab41092f5471fa0ff03023b19125769f0362099892b234c3"
                : "8f4ec01c65971f03043d9b24db29b032d7576c7347d95dc2d15bd11331bea747";
            if (!expected.equals(hash)) throw new IllegalArgumentException("wrong paired graph");
            for (String odor : new String[]{"A","B"}) {
                Path work = Files.createTempDirectory(Path.of(args[2]),"paired");
                String channel = IndexedProbe.prepare(new File(args[1]),work.toFile(),odor.equals("B"));
                Files.write(work.resolve("brain.olb"),graph);
                String inputs = hash+"/"+channel;
                if (args[0].equals("--prepare")) {
                    System.out.println(group+"/"+odor+" "+inputs);
                    continue;
                }
                for (int sign : new int[]{-1,1}) {
                    double[] trace = new double[20000*46];
                    readout.invoke(null,work.toString(),sign,trace);
                    ByteBuffer block = ByteBuffer.allocate(100*46*8).order(ByteOrder.LITTLE_ENDIAN);
                    for (double value : trace) {
                        if (!Double.isFinite(value)) throw new IllegalStateException("invalid state");
                        block.putDouble(value);
                        if (!block.hasRemaining()) {
                            sha.update(block.array());
                            block.clear();
                        }
                    }
                    System.out.println(group+"/"+odor+"/"+sign+" "+inputs+"/"+HexFormat.of().formatHex(sha.digest()));
                }
            }
        }
    }
}

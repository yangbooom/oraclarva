package org.oraclarva.mobile;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/** Compile and exercise the Android input verifier only. No library or JNI calls. */
final class IndexedPairedInputs {
    private static void reject(File source, File out, String group, byte[] graph) throws Exception {
        try {
            IndexedProbe.prepareLive(source,out,false,group,graph);
            throw new AssertionError("accepted wrong graph");
        } catch (IOException | IllegalArgumentException expected) {
            if (out.list().length != 0) throw new AssertionError("wrote invalid bundle");
        }
    }

    public static void main(String[] args) throws Exception {
        File source = new File(args[0]);
        for (String group : new String[]{"A+","B+"}) {
            byte[] graph = Files.readAllBytes(Path.of(args[1],group.charAt(0)+".olb"));
            for (String odor : new String[]{"A","B"}) {
                Path work = Files.createDirectory(Path.of(args[2],group+odor));
                String ids = IndexedProbe.prepareLive(source,work.toFile(),odor.equals("B"),group,graph);
                if (!Arrays.equals(graph,Files.readAllBytes(work.resolve("brain.olb"))))
                    throw new AssertionError("graph not applied");
                System.out.println(group+"/"+odor+" "+ids);
            }
            File out = Files.createTempDirectory(Path.of(args[2]),"invalid").toFile();
            reject(source,out,group.equals("A+")?"B+":"A+",graph);
            reject(source,out,"off",graph);
            reject(source,out,group,null);
            graph[22] ^= 1;
            reject(source,out,group,graph);
        }
    }
}

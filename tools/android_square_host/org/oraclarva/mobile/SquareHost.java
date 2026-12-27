package org.oraclarva.mobile;

import java.io.File;

/** Single host JVM trial in the same capture format as ResearchBenchmark. */
final class SquareHost {
    public static void main(String[] args) throws Exception {
        String[] hashes = SquareProbe.measure(new File(args[0]).getCanonicalFile(),args[1],args[2]);
        System.out.println("SquareProbe host JVM (no Android device)");
        System.out.printf("INSTRUMENTATION_RESULT: research={\"square\":\"%s\",\"odor\":\"%s\","
                + "\"ticks\":11000,\"prefix_sha256\":\"%s\",\"trace_sha256\":\"%s\","
                + "\"counts_sha256\":\"%s\"}%n",args[1],args[2],hashes[0],hashes[1],hashes[2]);
        System.out.println("INSTRUMENTATION_CODE: -1");
    }
}

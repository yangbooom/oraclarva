package org.oraclarva.mobile;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/** Host-only diagnostic. The zero-step refresh must never change the displayed frame. */
final class IndexedLatency {
    public static void main(String[] args) throws Exception {
        final int n = 20000;
        var state = new double[71];
        var refreshed = new double[71];
        var mesh = new float[210*7];
        var other = new float[mesh.length];
        var advance = new long[n];
        var redraw = new long[n];
        var validate = new long[n];
        var digest = new IndexedProbe.LiveDigest();
        String group = args[3], channel = args[4];
        int sign = Integer.parseInt(args[5]);
        if (!channel.equals("A") && !channel.equals("B")) throw new IllegalArgumentException("unknown odor");
        var odor = new IndexedProbe.OdorCheck(sign);
        System.loadLibrary("oraclarva_android");
        byte[] graph = group.equals("off") ? null :
            Files.readAllBytes(Path.of(args[2], group.charAt(0)+".olb"));
        long handle = IndexedProbe.openVerified(new File(args[0]), new File(args[1]), group, graph, channel.equals("B"), sign);
        if (handle == 0) throw new AssertionError("missing handle");
        try {
            IndexedProbe.liveAdvance(handle, 0, state, mesh);
            for (int t=0; t<n; ++t) {
                long a = System.nanoTime();
                IndexedProbe.liveAdvance(handle, 1, state, mesh);
                long b = System.nanoTime();
                IndexedProbe.liveAdvance(handle, 0, refreshed, other);
                long c = System.nanoTime();
                digest.append(state);
                odor.append(state);
                long d = System.nanoTime();
                advance[t]=b-a;
                redraw[t]=c-b;
                validate[t]=d-c;
                if (!Arrays.equals(state, refreshed) || !Arrays.equals(mesh, other))
                    throw new AssertionError("zero-step frame changed at "+t);
            }
            System.out.println("{\"indexed_bilateral\":\""+digest.finish()+"\",\"odor_left_max_abs\":"+odor.leftMax
                +",\"odor_right_max_abs\":"+odor.rightMax+",\"advance\":"+Arrays.toString(advance)
                +",\"refresh\":"+Arrays.toString(redraw)+",\"validate\":"+Arrays.toString(validate)+"}");
        } finally {
            IndexedProbe.liveClose(handle);
        }
    }
}

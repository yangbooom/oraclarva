package org.oraclarva.mobile;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** Host test for the exact incremental JNI path used by the Debug viewer. */
final class IndexedLiveHost {
    public static void main(String[] args) throws Exception {
        System.loadLibrary("oraclarva_android");
        byte[] graph = "off".equals(args[3]) ? null : Files.readAllBytes(Path.of(args[2], "0-1-"+args[3]+".olb"));
        long h = IndexedProbe.openVerified(new File(args[0]),new File(args[1]),args[3],graph,
                args[4].equals("B"),Integer.parseInt(args[5]));
        if (h==0) throw new AssertionError("missing live handle");
        try {
            double[] state = new double[71];
            float[] mesh = new float[210*7];
            ByteBuffer buffer = ByteBuffer.allocate(20000*71*8).order(ByteOrder.LITTLE_ENDIAN);
            IndexedProbe.liveAdvance(h,0,state,mesh);
            if (state[1]!=0) throw new AssertionError("clock advanced");
            for (int tick=1;tick<=20000;++tick) {
                IndexedProbe.liveAdvance(h,1,state,mesh);
                if (state[1]!=tick || state[2]!=tick*.001) throw new AssertionError("bad clock");
                for (double v:state) buffer.putDouble(v);
                for (int i=0;i<mesh.length;i+=7) {
                    for (int j=0;j<7;++j) if (!Float.isFinite(mesh[i+j])) throw new AssertionError("mesh");
                    double norm=0;
                    for (int j=3;j<6;++j) norm+=mesh[i+j]*mesh[i+j];
                    if (Math.abs(norm-1)>1e-5 || mesh[i+6]<0 || mesh[i+6]>1)
                        throw new AssertionError("normal or activation");
                }
            }
            try {
                IndexedProbe.liveAdvance(h,1,state,mesh);
                throw new AssertionError("accepted extra tick");
            } catch (IllegalStateException expected) {
                if (!"indexed trial complete".equals(expected.getMessage())) throw expected;
            }
            System.out.write(buffer.array());
        } finally {
            IndexedProbe.liveClose(h);
        }
    }
}

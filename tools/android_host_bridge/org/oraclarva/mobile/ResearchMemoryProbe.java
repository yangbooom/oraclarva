package org.oraclarva.mobile;

import java.nio.ByteBuffer;
import java.security.MessageDigest;
import java.lang.management.ManagementFactory;
import java.util.Arrays;
import java.util.HexFormat;

final class ResearchMemoryProbe {
    public static void main(String[] args) throws Exception {
        var bean=(com.sun.management.ThreadMXBean)ManagementFactory.getThreadMXBean();
        if (!bean.isThreadAllocatedMemoryEnabled()) bean.setThreadAllocatedMemoryEnabled(true);
        long id=Thread.currentThread().getId();
        double[] state=new double[69];
        float[] mesh=new float[1470];
        ByteBuffer buffer=ByteBuffer.allocate(69*8+1470*4);
        MessageDigest hash=MessageDigest.getInstance("SHA-256");
        long[][] stats=new long[40][20];
        long[] javaBytes=new long[39], latency=new long[38000];
        NativeBridge.nativeResearchProfile(0,stats[0]);
        long h=NativeBridge.nativeResearchCreateContinuous(args[0],Integer.parseInt(args[1]));
        try {
            NativeBridge.nativeResearchProfile(h,stats[1]);
            javaBytes[0]=bean.getThreadAllocatedBytes(id);
            for (int i=0; i<38000; ++i) {
                long start=System.nanoTime();
                NativeBridge.nativeResearchAdvance(h,1,state,mesh);
                latency[i]=System.nanoTime()-start;
                if (state[1]!=i+1) throw new AssertionError("clock");
                buffer.clear();
                for(double x:state) buffer.putDouble(x);
                for(float x:mesh) buffer.putFloat(x);
                hash.update(buffer.array());
                if ((i+1)%1000==0) {
                    int s=(i+1)/1000;
                    NativeBridge.nativeResearchProfile(h,stats[s+1]);
                    javaBytes[s]=bean.getThreadAllocatedBytes(id);
                }
            }
            System.err.println("{\"samples\":"+Arrays.deepToString(stats)+",\"java\":"+Arrays.toString(javaBytes)
                +",\"latency_ns\":"+Arrays.toString(latency)+",\"frames\":\""+HexFormat.of().formatHex(hash.digest())+"\"}");
            System.out.write(NativeBridge.nativeContinuousSnapshot(h));
        } finally {
            NativeBridge.nativeResearchDestroy(h);
        }
    }
}

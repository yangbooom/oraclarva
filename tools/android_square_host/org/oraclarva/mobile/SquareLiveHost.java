package org.oraclarva.mobile;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

/** One Display JNI experiment. Verify the GL mesh before recording each sample. */
final class SquareLiveHost {
    static void meshCheck(double[] state, float[] mesh) {
        for (int i=0; i<mesh.length; i+=7) {
            for (int j=0; j<7; ++j) if (!Float.isFinite(mesh[i+j])) throw new AssertionError("mesh");
            double norm=0;
            for (int j=3;j<6;++j) norm+=mesh[i+j]*mesh[i+j];
            if (Math.abs(norm-1)>1e-5 || mesh[i+6]<0 || mesh[i+6]>1)
                throw new AssertionError("normal or activation");
        }
        for (int node=0; node<13; node++) {
            int base=16*7*node;
            for (int axis=0; axis<3; axis++) {
                double sum=0;
                float max=1;
                for (int s=0;s<16;s++) {
                    float pos=mesh[base+s*7+axis];
                    sum+=pos;
                    max=Math.max(max,Math.abs(pos));
                    if (mesh[base+s*7+6]!=mesh[base+6]) throw new AssertionError("activation");
                }
                if (Math.abs(sum/16-state[30+node*3+axis])>2*Math.ulp(max))
                    throw new AssertionError("mesh position");
            }
        }
    }

    public static void main(String[] args) throws Exception {
        try (var animal=new SquareLive(new File(args[0]).getCanonicalFile(),args[1],args[2])) {
            double[] state=new double[71], again=new double[71];
            float[] mesh=new float[1470], other=new float[1470];
            var buffer=ByteBuffer.allocate(11000*71*8).order(ByteOrder.LITTLE_ENDIAN);
            for(int tick=0;tick<=11000;tick++) {
                animal.advance(tick==0?0:1,state,mesh);
                if(state[1]!=tick || state[2]!=tick*.001) throw new AssertionError("clock");
                meshCheck(state,mesh);
                if(tick>0) for(double value:state) buffer.putDouble(value);
                if(tick%1000==0) {
                    animal.advance(0,again,other);
                    if(!Arrays.equals(state,again) || !Arrays.equals(mesh,other))
                        throw new AssertionError("unstable refresh");
                }
            }
            try {
                animal.advance(1,state,mesh);
                throw new AssertionError("accepted extra tick");
            } catch (IllegalStateException expected) {
                if (!"square trial complete".equals(expected.getMessage())) throw expected;
            }
            System.out.write(buffer.array());
        }
    }
}

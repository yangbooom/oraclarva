package org.oraclarva.mobile;

import java.io.File;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;

/** Default behavior loads both DSOs and resolves the real JNI method without creating a model. */
final class IndexedHost {
    public static void main(String[] args) throws Exception {
        System.loadLibrary("oraclarva_android");
        System.loadLibrary("oraclarva_indexed");
        Method readout = IndexedProbe.class.getDeclaredMethod("readout", String.class, int.class, double[].class);
        readout.setAccessible(true);
        try {
            readout.invoke(null, null, 0, null);
            throw new AssertionError("indexed JNI accepted null input");
        } catch (InvocationTargetException e) {
            if (!(e.getCause() instanceof IllegalArgumentException) ||
                !"bad indexed probe arguments".equals(e.getCause().getMessage())) throw e;
        }
        if (args.length == 0) {
            System.out.println("linked-no-trial");
            return;
        }
        if (args.length != 3 || !args[0].equals("--run")) throw new IllegalArgumentException("expected --run source cache");
        for (String odor : new String[]{"A","B"}) {
            for (int sign : new int[]{-1,1}) {
                String result = IndexedProbe.measure(new File(args[1]),new File(args[2]),odor.equals("B"),sign);
                System.out.println(odor+"/"+sign+" "+result);
            }
        }
    }
}

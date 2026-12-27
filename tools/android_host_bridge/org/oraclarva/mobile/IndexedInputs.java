package org.oraclarva.mobile;

import java.io.File;

final class IndexedInputs {
    public static void main(String[] args) throws Exception {
        File source = new File(args[0]);
        for (String odor : new String[]{"A","B"}) {
            File target = new File(args[1],odor);
            if (!target.mkdir()) throw new IllegalStateException("expected empty work directory");
            boolean b = odor.equals("B");
            String channels = IndexedProbe.prepareLive(source,target,b,"off",null);
            if (java.nio.file.Files.mismatch(new File(source,"brain.olb").toPath(),
                                            new File(target,"brain.olb").toPath()) != -1)
                throw new AssertionError("off graph changed");
            try {
                IndexedProbe.prepareLive(source,target,b,"off",new byte[1]);
                throw new AssertionError("off accepted graph override");
            } catch (IllegalArgumentException expected) {}
            System.out.println(channels);
        }
    }
}

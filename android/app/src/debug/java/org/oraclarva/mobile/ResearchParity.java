package org.oraclarva.mobile;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

/** Step 98 seed 0 saved precision. This debug helper is shared with the host JVM. */
public final class ResearchParity {
    private final MessageDigest poses = sha(), events = sha();
    private final ByteBuffer xy = ByteBuffer.allocate(13 * 2 * 4).order(ByteOrder.BIG_ENDIAN);
    private final int[] previous = new int[7];
    private int ticks;
    private boolean finished;

    private static MessageDigest sha() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    public void accept(double[] state) {
        if (finished || ticks >= 10000 || state.length != 69 || state[1] != ticks+1)
            throw new IllegalStateException("Missing or out-of-order Step 98 sample");
        if (ticks % 10 == 0) {
            xy.clear();
            for (int node=0; node<13; node++) {
                for (int axis=0; axis<2; axis++) {
                    float value = (float)state[30+node*3+axis];
                    if (!Float.isFinite(value)) throw new IllegalStateException("Invalid posture");
                    xy.putFloat(value);
                }
            }
            poses.update(xy.array());
        }
        for (int i=0; i<7; i++) {
            double delta = state[10+i] - previous[i];
            if (delta != 0 && delta != 1) throw new IllegalStateException("Invalid event counter");
            events.update((byte)delta);
            previous[i] += (int)delta;
        }
        ticks++;
    }

    private static String hex(byte[] bytes) {
        StringBuilder text = new StringBuilder(64);
        for (byte value : bytes) {
            text.append(Character.forDigit((value & 255) >>> 4, 16));
            text.append(Character.forDigit(value & 15, 16));
        }
        return text.toString();
    }

    public String[] finish() {
        if (ticks != 10000 || finished) throw new IllegalStateException("Incomplete parity trial");
        finished = true;
        return new String[]{hex(poses.digest()), hex(events.digest())};
    }
}

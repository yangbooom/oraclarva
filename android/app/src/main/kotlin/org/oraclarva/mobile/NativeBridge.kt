package org.oraclarva.mobile

internal class NativeBridge private constructor() {
    companion object {
        init {
            System.loadLibrary("oraclarva_android")
        }

        @JvmStatic
        external fun nativeResearchAvailable(): Boolean

        @JvmStatic
        external fun nativeSpecializedAvailable(): Boolean

        @JvmStatic
        external fun nativeResearchCreate(path: String): Long

        @JvmStatic
        external fun nativeResearchCreateTouch(path: String, config: ByteArray): Long

        @JvmStatic
        external fun nativeResearchCreateContinuous(path: String, direction: Int): Long

        @JvmStatic
        external fun nativeResearchCreateConditioned(path: String, direction: Int, odorB: Boolean): Long

        @JvmStatic
        external fun nativeResearchAdvance(handle: Long, steps: Int, state: DoubleArray, vertices: FloatArray)

        @JvmStatic
        external fun nativeResearchDestroy(handle: Long)

        @JvmStatic
        external fun nativeBodyProbe(
            directory: String,
            fibers: Array<String>,
            levels: DoubleArray,
        ): DoubleArray

        @JvmStatic
        external fun nativeOdorProbe(graph: String, channels: String, samples: DoubleArray): IntArray

        @JvmStatic
        external fun nativeBrainProbe(graphPath: String): IntArray

        @JvmStatic
        external fun nativeCreate(
            repeatFixturePath: String,
            spatialFixturePath: String,
        ): Long

        @JvmStatic
        external fun nativeDestroy(handle: Long)

        @JvmStatic
        external fun nativeReset(handle: Long)

        @JvmStatic
        external fun nativeMaximumSteps(handle: Long): Int

        @JvmStatic
        external fun nativeAdvance(
            handle: Long,
            posteriorTouchIntensity: Double,
            lightEnabled: Boolean,
            originXM: Double,
            originYM: Double,
            originZM: Double,
            valueAtOriginWM2: Double,
            gradientXWM3: Double,
            gradientYWM3: Double,
            gradientZWM3: Double,
            temporalRateWM2S: Double,
            lowerBoundWM2: Double,
            upperBoundWM2: Double,
            steps: Int,
        ): Int

        @JvmStatic
        external fun nativeRenderCounts(handle: Long): IntArray

        @JvmStatic
        external fun nativeReadFrame(
            handle: Long,
            stateValues: DoubleArray,
            renderVertices: FloatArray,
            renderIndices: IntArray,
        ): Int
    }
}

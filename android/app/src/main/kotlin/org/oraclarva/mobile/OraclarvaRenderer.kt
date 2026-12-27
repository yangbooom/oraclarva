package org.oraclarva.mobile

import android.content.Context
import android.graphics.BitmapFactory
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import android.opengl.Matrix
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Locale
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.max
import kotlin.math.min

// Only completed probes from the same verified bundle share a comparison.
private val probeY = java.util.concurrent.ConcurrentHashMap<String, Double>()

internal class OraclarvaRenderer(
    private val context: Context,
    private val repeatFixturePath: String,
    private val spatialFixturePath: String,
    private val researchDirectory: java.io.File?,
    private val direction: Int,
    private val odorB: Boolean,
    private val headTouch: Boolean,
    private val continuous: Boolean,
    private val telemetry: (String) -> Unit,
    private val indexed: IndexedBackend? = null,
) : GLSurfaceView.Renderer {
    @Volatile
    private var lateralGradientWM3 = 0.0

    @Volatile
    private var verticalGradientWM3 = 0.0

    @Volatile
    private var simulationPaused = false

    private var organism: NativeOrganism? = null
    private val lifecycle = ResearchLifecycle()
    private var research: ResearchOrganism? = null
    private var loading: ResearchLoad? = null
    private var researchClock = ResearchDisplayClock()
    private var castWindow = CastWindow()
    private var lastResearchStep = 0
    private var program = 0
    private var backgroundProgram = 0
    private var backgroundTexture = 0
    private var backgroundAspect = 1f
    private var width = 1
    private var height = 1
    private var previousFrameNs = 0L
    private var accumulatorS = 0.0
    private var posteriorContactSteps = 2
    private var frameCounter = 0
    private var telemetryStartNs = 0L
    private val projection = FloatArray(16)
    private val view = FloatArray(16)
    private val model = FloatArray(16)
    private val viewModel = FloatArray(16)
    private val mvp = FloatArray(16)
    private var vertexBuffer: FloatBuffer? = null
    private var indexBuffer: MeshIndices? = null
    private var initialCenter: DoubleArray? = null
    private val backgroundVertices = ByteBuffer
        .allocateDirect(16 * Float.SIZE_BYTES)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()
        .apply {
            put(
                floatArrayOf(
                    -1f, -1f, 0f, 1f,
                    1f, -1f, 1f, 1f,
                    -1f, 1f, 0f, 0f,
                    1f, 1f, 1f, 0f,
                ),
            )
            position(0)
        }

    fun setPhysicalFieldGradients(lateralWM3: Double, verticalWM3: Double) {
        lateralGradientWM3 = lateralWM3.coerceIn(-6000.0, 6000.0)
        verticalGradientWM3 = verticalWM3.coerceIn(-6000.0, 6000.0)
    }

    fun pulsePosteriorContact() {
        posteriorContactSteps = 2
    }

    fun setSimulationPaused(paused: Boolean) {
        simulationPaused = paused
    }

    // A separate display can reuse the GL scene without opening a second organism.
    internal fun prepareScene() {
        GLES30.glClearColor(0.015f, 0.018f, 0.022f, 1.0f)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)
        program = linkProgram(VERTEX_SHADER, FRAGMENT_SHADER)
        backgroundProgram = linkProgram(BACKGROUND_VERTEX_SHADER, BACKGROUND_FRAGMENT_SHADER)
        backgroundTexture = loadBackgroundTexture()
    }

    internal fun drawExternalFrame(frame: NativeFrame?) {
        check(researchDirectory != null && research == null && organism == null)
        if (frame == null) {
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
            drawBackground()
        } else {
            if (vertexBuffer == null) allocateBuffers(frame)
            draw(frame)
        }
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        prepareScene()
        if (researchDirectory == null) {
            ensureOrganism()
        } else lifecycle.surface {
            research?.publisher?.pause()
            research?.adopt()
            if (direction != 0 && research == null) {
                if (loading == null) {
                    telemetry(if (indexed != null) "Research · checking frozen ${indexed.group} graph…"
                        else if (continuous) "Research · checking live training inputs…"
                        else "Research · verifying inputs and running three training cycles…")
                    loading = ResearchLoad(researchDirectory, direction, odorB, continuous, indexed)
                }
            } else {
                try {
                    val instance = research ?: ResearchOrganism(researchDirectory, headTouch = headTouch, displayCast = true).also { research = it }
                    allocateBuffers(instance.frame)
                    if (headTouch && instance.frame.stepIndex == 0) telemetry("Research · head touch scheduled at 12.000 s")
                } catch (error: Exception) {
                    telemetry("Research bundle rejected · check local files and MuJoCo version")
                }
            }
        }
        previousFrameNs = 0L
        accumulatorS = 0.0
        telemetryStartNs = System.nanoTime()
        frameCounter = 0
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        this.width = max(1, width)
        this.height = max(1, height)
        GLES30.glViewport(0, 0, this.width, this.height)
    }

    override fun onDrawFrame(gl: GL10?) {
        val now = System.nanoTime()
        if (researchDirectory != null) {
            lifecycle.frame { reset ->
                if (reset) {
                    research?.adopt()
                    researchClock = ResearchDisplayClock()
                    castWindow = CastWindow()
                    research?.frame?.let { castWindow.describe(it) }
                    lastResearchStep = research?.frame?.stepIndex ?: 0
                    telemetryStartNs = now
                    frameCounter = 0
                }
                loading?.let { job ->
                    try {
                        job.poll()?.let { instance ->
                            loading = null
                            research = instance
                            allocateBuffers(instance.frame)
                            lastResearchStep = 0
                            telemetryStartNs = now
                            frameCounter = 0
                            telemetry(if (continuous) "Research · ${instance.protocol} · live training"
                                else "Research · ${instance.protocol} · 20 s probe ready")
                        }
                    } catch (error: Exception) {
                        release()
                        telemetry("Research training stopped · check model, seed and protocol")
                        return@frame
                    }
                }
                research?.let {
                    val publisher = it.publisher
                    if (publisher != null) {
                        try {
                            publisher.read(simulationPaused)
                        } catch (error: IllegalStateException) {
                            release()
                            telemetry("Indexed worker stopped · invalid native state")
                            return@frame
                        }
                        val published = it.frame
                        draw(published)
                        updateTelemetry(now, published)
                        return@frame
                    }
                    // Cap work per display frame, keeping the physical integration step fixed.
                    val remaining = when {
                        headTouch -> 40000 - it.frame.stepIndex
                        continuous -> 38000 - it.frame.stepIndex
                        direction != 0 -> 20000 - it.frame.stepIndex
                        else -> Int.MAX_VALUE
                    }
                    val ticks = researchClock.next(now, simulationPaused, remaining)
                    try {
                        researchClock.refresh(ticks) {
                            val expectedTick = it.frame.stepIndex + ticks
                            val advanceStart = System.nanoTime()
                            it.advance(ticks)
                            researchClock.recordAdvance(ticks, System.nanoTime() - advanceStart)
                            it.frame.verifyResearchFrame(expectedTick)
                        }
                    } catch (error: IllegalStateException) {
                        release()
                        telemetry("Research simulation stopped · invalid native state")
                        return@frame
                    }
                    researchClock.measured(ticks, System.nanoTime() - now)
                    draw(it.frame)
                    updateTelemetry(now, it.frame)
                } ?: run {
                    GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
                    drawBackground()
                }
            }
            return
        }
        if (previousFrameNs == 0L) previousFrameNs = now
        val elapsedS = min(0.05, (now - previousFrameNs) * 1e-9)
        previousFrameNs = now
        accumulatorS += elapsedS
        val steps = if (simulationPaused) {
            accumulatorS = 0.0
            0
        } else {
            min(MAX_STEPS_PER_FRAME, (accumulatorS / FIXED_DT_S).toInt())
        }
        val native = ensureOrganism()
        val field = PhysicalLightField(
            gradientYWM3 = lateralGradientWM3,
            gradientZWM3 = verticalGradientWM3,
        )
        if (steps > 0) {
            val contact = min(steps, posteriorContactSteps)
            if (contact > 0) {
                native.advance(field, contact, posteriorTouchIntensity = 1.0)
                posteriorContactSteps -= contact
            }
            if (steps > contact) native.advance(field, steps - contact)
            accumulatorS -= steps * FIXED_DT_S
        }
        val frame = native.readFrame()
        draw(frame)
        updateTelemetry(now, frame)
    }

    fun pauseResearch() {
        lifecycle.pause()
        research?.publisher?.pause()
    }
    fun resumeResearch() = lifecycle.resume()

    fun destroyResearch() = lifecycle.destroy {
        // No GL calls here. The Activity may already have stopped its GL thread.
        research?.adopt()
        release()
    }

    fun release() {
        loading?.close()
        loading = null
        research?.close()
        research = null
        organism?.close()
        organism = null
        vertexBuffer = null
        indexBuffer = null
        initialCenter = null
        previousFrameNs = 0L
    }

    private fun ensureOrganism(): NativeOrganism {
        organism?.let { return it }
        val created = NativeOrganism(repeatFixturePath, spatialFixturePath)
        val frame = created.readFrame()
        allocateBuffers(frame)
        organism = created
        posteriorContactSteps = 2
        return created
    }

    private fun allocateBuffers(frame: NativeFrame) {
        vertexBuffer = ByteBuffer
            .allocateDirect(frame.vertices.size * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        indexBuffer = MeshIndices(frame.indices, fixed = researchDirectory != null)
    }

    private fun draw(frame: NativeFrame) {
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
        drawBackground()

        var centerX = 0.0
        var centerY = 0.0
        var centerZ = 0.0
        for (node in 0 until 13) {
            centerX += frame.state[30 + node * 3]
            centerY += frame.state[31 + node * 3]
            centerZ += frame.state[32 + node * 3]
        }
        centerX /= 13.0
        centerY /= 13.0
        centerZ /= 13.0
        val origin = initialCenter ?: doubleArrayOf(centerX, centerY, centerZ).also {
            initialCenter = it
        }

        val vertices = vertexBuffer ?: return
        val fullBody = researchDirectory != null
        // Follow long runs only once the center leaves the camera's dead zone.
        if (fullBody) {
            origin[0] = origin[0].coerceIn(centerX - 250.0, centerX + 250.0)
            origin[1] = origin[1].coerceIn(centerY - 150.0, centerY + 150.0)
        }
        val xScale = if (fullBody) WORLD_SCALE else WORLD_SCALE * BODY_AXIAL_SCALE
        val radialScale = if (fullBody) WORLD_SCALE else WORLD_SCALE * BODY_RADIAL_SCALE
        vertices.clear()
        for (offset in frame.vertices.indices step NativeOrganism.VERTEX_STRIDE) {
            vertices.put(
                ((frame.vertices[offset] - origin[0]) * xScale).toFloat(),
            )
            vertices.put(
                ((frame.vertices[offset + 1] - origin[1]) * radialScale).toFloat(),
            )
            vertices.put(
                ((frame.vertices[offset + 2] - origin[2]) * radialScale).toFloat(),
            )
            vertices.put(frame.vertices[offset + 3])
            vertices.put(frame.vertices[offset + 4])
            vertices.put(frame.vertices[offset + 5])
            vertices.put(frame.vertices[offset + 6])
        }
        vertices.position(0)
        val indices = indexBuffer?.forDraw(frame.indices) ?: return

        val aspect = width.toFloat() / height.toFloat()
        Matrix.orthoM(projection, 0, -1.35f * aspect, 1.35f * aspect, -1.35f, 1.35f, 0.1f, 10f)
        Matrix.setLookAtM(view, 0, 0f, 2.8f, 1.7f, 0f, 0f, 0f, 0f, 0f, 1f)
        Matrix.setIdentityM(model, 0)
        if (fullBody) Matrix.translateM(model, 0, 0f, 0f, -0.1f)
        else Matrix.translateM(model, 0, -0.55f, 0f, -0.45f)
        Matrix.rotateM(model, 0, -10f, 0f, 1f, 0f)
        Matrix.multiplyMM(viewModel, 0, view, 0, model, 0)
        Matrix.multiplyMM(mvp, 0, projection, 0, viewModel, 0)

        GLES30.glUseProgram(program)
        val mvpLocation = GLES30.glGetUniformLocation(program, "uMvp")
        GLES30.glUniformMatrix4fv(mvpLocation, 1, false, mvp, 0)
        vertices.position(0)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, 28, vertices)
        vertices.position(3)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 3, GLES30.GL_FLOAT, false, 28, vertices)
        vertices.position(6)
        GLES30.glEnableVertexAttribArray(2)
        GLES30.glVertexAttribPointer(2, 1, GLES30.GL_FLOAT, false, 28, vertices)
        GLES30.glDrawElements(
            GLES30.GL_TRIANGLES,
            frame.indices.size,
            GLES30.GL_UNSIGNED_INT,
            indices,
        )
        GLES30.glDisableVertexAttribArray(0)
        GLES30.glDisableVertexAttribArray(1)
        GLES30.glDisableVertexAttribArray(2)
    }

    private fun drawBackground() {
        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glUseProgram(backgroundProgram)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, backgroundTexture)
        GLES30.glUniform1i(
            GLES30.glGetUniformLocation(backgroundProgram, "uTexture"),
            0,
        )
        GLES30.glUniform1f(
            GLES30.glGetUniformLocation(backgroundProgram, "uViewportAspect"),
            width.toFloat() / height.toFloat(),
        )
        GLES30.glUniform1f(
            GLES30.glGetUniformLocation(backgroundProgram, "uTextureAspect"),
            backgroundAspect,
        )
        backgroundVertices.position(0)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, backgroundVertices)
        backgroundVertices.position(2)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, backgroundVertices)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        GLES30.glDisableVertexAttribArray(0)
        GLES30.glDisableVertexAttribArray(1)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
    }

    private fun loadBackgroundTexture(): Int {
        val textureIds = IntArray(1)
        GLES30.glGenTextures(1, textureIds, 0)
        val texture = textureIds[0]
        check(texture != 0) { "cannot allocate habitat texture" }
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texture)
        GLES30.glTexParameteri(
            GLES30.GL_TEXTURE_2D,
            GLES30.GL_TEXTURE_MIN_FILTER,
            GLES30.GL_LINEAR,
        )
        GLES30.glTexParameteri(
            GLES30.GL_TEXTURE_2D,
            GLES30.GL_TEXTURE_MAG_FILTER,
            GLES30.GL_LINEAR,
        )
        GLES30.glTexParameteri(
            GLES30.GL_TEXTURE_2D,
            GLES30.GL_TEXTURE_WRAP_S,
            GLES30.GL_CLAMP_TO_EDGE,
        )
        GLES30.glTexParameteri(
            GLES30.GL_TEXTURE_2D,
            GLES30.GL_TEXTURE_WRAP_T,
            GLES30.GL_CLAMP_TO_EDGE,
        )
        val bitmap = checkNotNull(
            BitmapFactory.decodeResource(context.resources, R.drawable.habitat_plate),
        ) { "cannot decode habitat background" }
        backgroundAspect = bitmap.width.toFloat() / bitmap.height.toFloat()
        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, bitmap, 0)
        bitmap.recycle()
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, 0)
        return texture
    }

    private fun updateTelemetry(now: Long, frame: NativeFrame) {
        frameCounter += 1
        val intervalS = (now - telemetryStartNs) * 1e-9
        if (intervalS < 0.25) return
        val fps = frameCounter / intervalS
        frameCounter = 0
        telemetryStartNs = now
        if (researchDirectory != null) {
            val ratio = (frame.stepIndex-lastResearchStep) * FIXED_DT_S / intervalS
            lastResearchStep = frame.stepIndex
            val probe = if (headTouch) {
                val phase = when (frame.stepIndex) {
                    in 0 until 12000 -> "Baseline · touch at 12.000 s"
                    in 12000 until 12500 -> "Head touch · 34 inputs at 150 Hz"
                    in 12500 until 40000 -> "After touch · inputs off"
                    else -> "40 s trial complete"
                }
                "$phase\nMDN · brain ${frame.state[23].toLong()} · delivered ${frame.state[19].toLong()}" +
                    " · axial ${frame.state[24].toLong()}\n"
            } else if (continuous) {
                val active = checkNotNull(research)
                ContinuousObservation.describe(frame.state, active.protocol, active.bundleHash, direction)
            } else if (direction != 0) {
                val y = (0..12).sumOf { frame.state[31 + it*3] } / 13.0
                val odor = if (odorB) "B" else "A"
                val done = frame.stepIndex == 20000
                val phase = if (done) "complete" else "probe"
                val key = research!!.bundleHash + (indexed?.let { "/indexed/${it.group}" } ?: "")
                if (done) probeY["$key/$odor/$direction"] = y
                fun value(name: String, sign: Int): String =
                    probeY["$key/$name/$sign"]?.let { String.format(Locale.US, "%+.2f", it) } ?: "…"
                val comparison = if (done) {
                    "20 s Y (µm)    +Y / −Y\n" +
                        "A  ${value("A", 1)} / ${value("A", -1)}    B  ${value("B", 1)} / ${value("B", -1)}\n"
                } else ""
                String.format(
                    Locale.US, "%s · %s · Y %+.2f µm\nOdor $odor L/R %.3f / %.3f · 5000 m⁻¹\n",
                    research?.protocol, phase, y, frame.state[17], frame.state[18],
                ) + comparison
            } else if (research?.specialized == true) "Experimental physics · " else ""
            val counts = (10..15).joinToString("/") { frame.state[it].toLong().toString() }
            telemetry(
                String.format(
                    Locale.US,
                    probe + researchClock.takeTiming() + "LIVE JNI · t %.3f s · %.2fx real time · %.1f fps\nA27h A1–A6 %s · %s\n%s\n" +
                        "Color shows muscle activation · release_validated=false",
                    frame.timeS, ratio, fps, counts, frame.castLabel(), castWindow.describe(frame),
                ),
            )
            return
        }
        telemetry(
            String.format(
                Locale.US,
                "C++  t %.3f s   forward %.2f µm   yaw %+.2f°   pitch %+.2f°\n" +
                    "GL %.1f fps   spikes %d   release_validated=false",
                frame.timeS,
                frame.anatomicalForwardUm,
                frame.headingDeg,
                frame.pitchDeg,
                fps,
                frame.spatialSpikeTotal,
            ),
        )
    }

    private fun linkProgram(vertexSource: String, fragmentSource: String): Int {
        val vertex = compileShader(GLES30.GL_VERTEX_SHADER, vertexSource)
        val fragment = compileShader(GLES30.GL_FRAGMENT_SHADER, fragmentSource)
        val result = GLES30.glCreateProgram()
        GLES30.glAttachShader(result, vertex)
        GLES30.glAttachShader(result, fragment)
        GLES30.glLinkProgram(result)
        val status = IntArray(1)
        GLES30.glGetProgramiv(result, GLES30.GL_LINK_STATUS, status, 0)
        GLES30.glDeleteShader(vertex)
        GLES30.glDeleteShader(fragment)
        check(status[0] == GLES30.GL_TRUE) {
            "OpenGL program link failed: ${GLES30.glGetProgramInfoLog(result)}"
        }
        return result
    }

    private fun compileShader(type: Int, source: String): Int {
        val shader = GLES30.glCreateShader(type)
        // Some GLES drivers require #version to be the first byte, while Kotlin
        // multiline literals include a leading newline and indentation.
        GLES30.glShaderSource(shader, source.trimIndent())
        GLES30.glCompileShader(shader)
        val status = IntArray(1)
        GLES30.glGetShaderiv(shader, GLES30.GL_COMPILE_STATUS, status, 0)
        check(status[0] == GLES30.GL_TRUE) {
            "OpenGL shader compile failed: ${GLES30.glGetShaderInfoLog(shader)}"
        }
        return shader
    }

    companion object {
        private const val FIXED_DT_S = 0.001
        private const val MAX_STEPS_PER_FRAME = 50
        private const val WORLD_SCALE = 0.002
        private const val BODY_AXIAL_SCALE = 0.73
        private const val BODY_RADIAL_SCALE = 1.20
        private const val VERTEX_SHADER = """
            #version 300 es
            layout(location = 0) in vec3 aPosition;
            layout(location = 1) in vec3 aNormal;
            layout(location = 2) in float aActivation;
            uniform mat4 uMvp;
            out vec3 vNormal;
            out float vActivation;
            void main() {
                gl_Position = uMvp * vec4(aPosition, 1.0);
                vNormal = aNormal;
                vActivation = clamp(aActivation, 0.0, 1.0);
            }
        """
        private const val FRAGMENT_SHADER = """
            #version 300 es
            precision mediump float;
            in vec3 vNormal;
            in float vActivation;
            out vec4 color;
            void main() {
                vec3 teal = vec3(0.28, 0.79, 0.72);
                vec3 activeColor = vec3(0.96, 0.25, 0.48);
                vec3 lightDirection = normalize(vec3(-0.4, 0.3, 1.0));
                float diffuse = 0.48 + 0.52 * max(dot(normalize(vNormal), lightDirection), 0.0);
                color = vec4(mix(teal, activeColor, vActivation) * diffuse, 0.68);
            }
        """
        private const val BACKGROUND_VERTEX_SHADER = """
            #version 300 es
            layout(location = 0) in vec2 aPosition;
            layout(location = 1) in vec2 aTexCoord;
            out vec2 vTexCoord;
            void main() {
                gl_Position = vec4(aPosition, 0.99, 1.0);
                vTexCoord = aTexCoord;
            }
        """
        private const val BACKGROUND_FRAGMENT_SHADER = """
            #version 300 es
            precision mediump float;
            uniform sampler2D uTexture;
            uniform float uViewportAspect;
            uniform float uTextureAspect;
            in vec2 vTexCoord;
            out vec4 color;
            void main() {
                vec2 uv = vTexCoord;
                if (uViewportAspect > uTextureAspect) {
                    uv.y = 0.5 + (uv.y - 0.5) * (uTextureAspect / uViewportAspect);
                } else {
                    uv.x = 0.5 + (uv.x - 0.5) * (uViewportAspect / uTextureAspect);
                }
                color = texture(uTexture, uv);
            }
        """
    }
}

package org.oraclarva.mobile

import android.app.Activity
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.Window
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import java.io.File
import java.util.Locale

class MainActivity : Activity() {
    private var direction = 0
    private var odorB = false
    private val odorName get() = if (odorB) "B" else "A"
    private var reduced = false
    private var uniformAvailable = false
    private val indexedReplay by lazy {
        (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0 &&
            assets.list("")?.contains("indexed98.bin") == true
    }
    private val modelMenu get() = uniformAvailable || trainingAvailable || indexedReplay
    private var trainingAvailable = false
    private var touchAvailable = false
    private var headTouch = false
    private var continuous = false
    private val gradientLabel get() = if (direction > 0) "+Y" else "−Y"
    private var researchDirectory: File? = null
    private var surface: OraclarvaSurfaceView? = null
    private var telemetryPanel: TextView? = null
    private var lightMarker: ImageView? = null
    private var toolMessage: TextView? = null
    private var lateralGradient = 0.0
    private var verticalGradient = 0.0
    private var latestTelemetry = "Initializing native closed loop…"
    private var simulationPaused = false
    private var observeExpanded = false
    private var brainProbe: String? = null
    private var lightX = 0.77f
    private var lightY = 0.39f

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        requestWindowFeature(Window.FEATURE_NO_TITLE)
        @Suppress("DEPRECATION")
        window.decorView.systemUiVisibility =
            View.SYSTEM_UI_FLAG_FULLSCREEN or
            View.SYSTEM_UI_FLAG_HIDE_NAVIGATION or
            View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY or
            View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN or
            View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION or
            View.SYSTEM_UI_FLAG_LAYOUT_STABLE

        val training = File(filesDir.canonicalFile, "conditioning98/seed0")
        val uniform = File(filesDir.canonicalFile, "research98/seed0")
        val researchBuild = NativeBridge.nativeResearchAvailable()
        uniformAvailable = researchBuild && uniform.isDirectory
        trainingAvailable = researchBuild && training.isDirectory
        touchAvailable = uniformAvailable && File(filesDir, "touch98/seed0/touch.cfg").isFile
        direction = savedInstanceState?.getInt("direction") ?: 0
        odorB = savedInstanceState?.getBoolean("odorB") ?: false
        continuous = savedInstanceState?.getBoolean("continuous") ?: false
        headTouch = savedInstanceState?.getBoolean("headTouch") ?: false
        val savedReduced = savedInstanceState?.takeIf { it.containsKey("reduced") }?.getBoolean("reduced")
        val model = ModelSelection.resolve(savedReduced, direction, headTouch, uniformAvailable)
        reduced = model == ModelSelection.REDUCED
        if (!model.available(uniformAvailable, trainingAvailable, touchAvailable)) {
            android.app.AlertDialog.Builder(this)
                .setTitle("Step 98 unavailable")
                .setMessage("The selected research files or native build are missing. No simulation started.")
                .setCancelable(false)
                .setPositiveButton("Open reduced model") { _, _ ->
                    direction = 0
                    headTouch = false
                    odorB = false
                    continuous = false
                    reduced = true
                    recreate()
                }
                .setNegativeButton("Close") { _, _ -> finish() }
                .show()
            return
        }
        researchDirectory = when (model) {
            ModelSelection.REDUCED -> null
            ModelSelection.TRAINING -> training
            else -> uniform
        }
        val repeatFixture = if (researchDirectory == null) materializeFixture("repeat_crawl_native_v1.tsv") else null
        val spatialFixture = if (researchDirectory == null) materializeFixture("spatial_environment_native_v1.tsv") else null
        val root = FrameLayout(this).apply {
            setBackgroundColor(BLACK)
        }
        val createdSurface = OraclarvaSurfaceView(
            this,
            repeatFixture?.absolutePath.orEmpty(),
            spatialFixture?.absolutePath.orEmpty(),
            researchDirectory,
            direction,
            odorB,
            headTouch,
            continuous,
            { value ->
                runOnUiThread {
                    latestTelemetry = value
                    if (researchDirectory != null && value.startsWith("Research ")) {
                        observeExpanded = true
                        telemetryPanel?.visibility = View.VISIBLE
                    }
                    if (observeExpanded) telemetryPanel?.text = observationCopy()
                }
            },
            { x, y -> runOnUiThread { setLightField(x, y) } },
        )
        surface = createdSurface
        root.addView(
            createdSurface,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            ),
        )

        if (researchDirectory == null) addLightMarker(root)
        addHeader(root, createdSurface)
        if (researchDirectory == null) addToolRail(root, createdSurface)
        addObservationPanel(root)
        addModelBadge(root)
        setContentView(root)

        if (researchDirectory == null) root.post {
            setLightField(lightX, lightY)
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        outState.putBoolean("reduced", reduced)
        outState.putInt("direction", direction)
        outState.putBoolean("odorB", odorB)
        outState.putBoolean("headTouch", headTouch)
        outState.putBoolean("continuous", continuous)
        super.onSaveInstanceState(outState)
    }

    override fun onDestroy() {
        surface?.destroyResearch()
        surface = null
        super.onDestroy()
    }

    override fun onResume() {
        super.onResume()
        surface?.onResume()
    }

    override fun onPause() {
        surface?.onPause()
        super.onPause()
    }

    private fun addHeader(root: FrameLayout, createdSurface: OraclarvaSurfaceView) {
        val header = FrameLayout(this).apply {
            setBackgroundColor(Color.argb(222, 3, 7, 11))
            elevation = dp(8).toFloat()
        }
        root.addView(
            header,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(66),
                Gravity.TOP,
            ),
        )

        val brand = text("ORACLARVA", 20f, Typeface.create("sans-serif-light", Typeface.NORMAL)).apply {
            setTextColor(IVORY)
            letterSpacing = 0.34f
            contentDescription = "Oraclarva"
        }
        header.addView(
            brand,
            FrameLayout.LayoutParams(dp(300), ViewGroup.LayoutParams.MATCH_PARENT, Gravity.START).apply {
                marginStart = dp(36)
            },
        )

        val habitatTab = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
        }
        if (modelMenu) {
            habitatTab.isFocusable = true
            habitatTab.contentDescription = "Choose model and sensory protocol"
            habitatTab.setOnClickListener {
                data class Choice(val label: String, val sign: Int = 0, val b: Boolean = false,
                                  val live: Boolean = false, val touch: Boolean = false, val reduced: Boolean = false,
                                  val indexed: String? = null)
                val options = mutableListOf(Choice("Reduced model · illustrative habitat", reduced = true))
                if (uniformAvailable) options.add(Choice("Step 98 · uniform odor"))
                if (trainingAvailable) {
                    options.add(Choice("Train · odor A +Y", 1))
                    options.add(Choice("Train · odor A −Y", -1))
                    val training = File(filesDir.canonicalFile, "conditioning98/seed0")
                    if (File(training, "brain_b.orn").isFile) {
                        options.add(Choice("Train · odor B +Y", 1, b = true))
                        options.add(Choice("Train · odor B −Y", -1, b = true))
                    }
                    if ((applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0 &&
                        File(training, "brain_b.orn").isFile &&
                        assets.list("indexed98")?.toSet()?.containsAll(listOf("A.olb", "B.olb")) == true) {
                        for (group in listOf("A+", "B+", "off")) for (odor in listOf("A", "B")) for (sign in listOf(1,-1)) {
                            val gradient = if (sign == 1) "+Y" else "−Y"
                            options.add(Choice("Live indexed · ${indexedLabel(group)} · odor $odor $gradient",
                                sign, b = odor == "B", indexed = group))
                        }
                    }
                    val manifest = File(training, "manifest.json")
                    val canObserveContinuous = runCatching {
                        check(manifest.canonicalFile == manifest && manifest.length() in 1L..65536L)
                        val contents = manifest.readBytes()
                        val condition = org.json.JSONObject(String(contents, Charsets.UTF_8)).getString("training")
                        continuousEligible(condition, NativeBridge.nativeSpecializedAvailable(),
                            researchManifestHash(contents))
                    }.getOrDefault(false)
                    if (canObserveContinuous) {
                        options.add(Choice("Continuous · 18 s training + 20 s odor A +Y", 1, live = true))
                        options.add(Choice("Continuous · 18 s training + 20 s odor A −Y", -1, live = true))
                    }
                }
                if (touchAvailable) options.add(Choice("Head touch · 12 s onset · 40 s trial", touch = true))
                android.app.AlertDialog.Builder(this)
                    .setTitle("New trial · Step 98 modes are experimental")
                    .setItems((options.map { it.label } + if (indexedReplay)
                        listOf("Saved replay · Indexed A+ / B+ / learning off") else emptyList()).toTypedArray()) { _, selection ->
                        if (indexedReplay && selection == options.size) {
                            startActivity(android.content.Intent().setClassName(this@MainActivity,
                                "org.oraclarva.mobile.IndexedPlaybackActivity"))
                            return@setItems
                        }
                        val choice = options[selection]
                        if (choice.indexed != null) {
                            val trial = android.content.Intent().setClassName(this@MainActivity,
                                "org.oraclarva.mobile.IndexedLiveActivity")
                                .putExtra("group", choice.indexed).putExtra("sign", choice.sign)
                                .putExtra("odor", if (choice.b) "B" else "A")
                            android.app.AlertDialog.Builder(this@MainActivity)
                                .setTitle("Indexed simulation timing")
                                .setItems(arrayOf("Display thread · standard", "Background physics · experimental")) { _, mode ->
                                    startActivity(trial.putExtra("async", mode))
                                }.show()
                            return@setItems
                        }
                        reduced = choice.reduced
                        headTouch = choice.touch
                        direction = choice.sign
                        odorB = choice.b
                        continuous = choice.live
                        recreate()
                    }.show()
            }
        }
        habitatTab.addView(
            text(if (modelMenu) "MODE ▾" else "HABITAT", 11f, Typeface.create("sans-serif-medium", Typeface.NORMAL)).apply {
                setTextColor(MINT)
                letterSpacing = 0.26f
                gravity = Gravity.CENTER
            },
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, 0, 1f),
        )
        habitatTab.addView(
            View(this).apply { setBackgroundColor(MINT) },
            LinearLayout.LayoutParams(dp(74), dp(1)),
        )
        header.addView(
            habitatTab,
            FrameLayout.LayoutParams(dp(180), dp(60), Gravity.CENTER),
        )

        val rightControls = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = roundedBackground(Color.argb(126, 7, 12, 17), BORDER, dp(28).toFloat())
            setPadding(dp(6), 0, dp(12), 0)
        }
        val pause = ImageButton(this).apply {
            setImageResource(android.R.drawable.ic_media_pause)
            drawable.mutate().setTint(IVORY)
            background = null
            contentDescription = "Pause simulation"
            setOnClickListener {
                simulationPaused = !simulationPaused
                createdSurface.setSimulationPaused(simulationPaused)
                setImageResource(
                    if (simulationPaused) android.R.drawable.ic_media_play
                    else android.R.drawable.ic_media_pause,
                )
                drawable.mutate().setTint(IVORY)
                contentDescription =
                    if (simulationPaused) "Resume simulation" else "Pause simulation"
                toolMessage?.apply {
                    text = if (simulationPaused) "SIMULATION PAUSED" else "LIVE CLOSED LOOP"
                    setTextColor(if (simulationPaused) WARM else MUTED)
                }
            }
        }
        rightControls.addView(pause, LinearLayout.LayoutParams(dp(48), dp(44)))
        rightControls.addView(
            View(this).apply { setBackgroundColor(BORDER) },
            LinearLayout.LayoutParams(dp(1), dp(28)),
        )
        val observe = text("OBSERVE", 11f, Typeface.create("sans-serif-medium", Typeface.NORMAL)).apply {
            setTextColor(MINT)
            letterSpacing = 0.20f
            gravity = Gravity.CENTER
            isClickable = true
            isFocusable = true
            contentDescription = "Show simulation observation details"
            setOnClickListener {
                observeExpanded = !observeExpanded
                if (researchDirectory == null && observeExpanded && brainProbe == null) checkLocalBrain()
                telemetryPanel?.apply {
                    text = observationCopy()
                    visibility = if (observeExpanded) View.VISIBLE else View.GONE
                }
                alpha = if (observeExpanded) 1f else 0.82f
                contentDescription =
                    if (observeExpanded) "Hide simulation observation details"
                    else "Show simulation observation details"
            }
        }
        rightControls.addView(observe, LinearLayout.LayoutParams(dp(112), dp(44)))
        header.addView(
            rightControls,
            FrameLayout.LayoutParams(dp(180), dp(44), Gravity.END or Gravity.CENTER_VERTICAL).apply {
                marginEnd = dp(26)
            },
        )
    }

    private fun addToolRail(root: FrameLayout, createdSurface: OraclarvaSurfaceView) {
        val rail = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = roundedBackground(Color.argb(220, 3, 8, 13), BORDER, dp(24).toFloat())
            clipToOutline = true
            elevation = dp(7).toFloat()
        }
        val light = toolCard(
            label = "LIGHT",
            icon = R.drawable.ic_light_mode_24,
            selected = true,
            enabled = true,
            description = "Light tool selected. Drag on the habitat to move the physical light field.",
        )
        light.setOnClickListener {
            toolMessage?.apply {
                text = getString(R.string.drag_light_in_habitat)
                setTextColor(MINT)
            }
        }
        rail.addView(light, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))
        rail.addView(divider(), LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)))

        val ground = toolCard(
            label = "GROUND",
            icon = R.drawable.ic_grain_24,
            selected = false,
            enabled = false,
            description = "Ground editing unavailable. Friction is still a fixed fitted model parameter.",
        )
        rail.addView(ground, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))
        rail.addView(divider(), LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)))

        val obstacle = toolCard(
            label = "OBSTACLE",
            icon = R.drawable.ic_bubble_chart_24,
            selected = false,
            enabled = true,
            description = "Pulse a two millisecond posterior physical contact stimulus.",
        )
        obstacle.setOnClickListener {
            createdSurface.pulsePosteriorContact()
            toolMessage?.apply {
                text = getString(R.string.contact_pulse)
                setTextColor(WARM)
                postDelayed({
                    text = getString(R.string.drag_light_in_habitat)
                    setTextColor(MUTED)
                }, 1100L)
            }
        }
        rail.addView(obstacle, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))

        val footer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
        }
        toolMessage = text("DRAG LIGHT IN HABITAT", 7.5f, Typeface.MONOSPACE).apply {
            setTextColor(MUTED)
            letterSpacing = 0.08f
            gravity = Gravity.CENTER
            maxLines = 1
        }
        footer.addView(
            toolMessage,
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f),
        )
        footer.addView(
            pageIndicator(),
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(32)),
        )
        rail.addView(footer, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(58)))

        root.addView(
            rail,
            FrameLayout.LayoutParams(dp(124), ViewGroup.LayoutParams.MATCH_PARENT, Gravity.START).apply {
                topMargin = dp(86)
                bottomMargin = dp(24)
                marginStart = dp(22)
            },
        )
    }

    private fun addLightMarker(root: FrameLayout) {
        lightMarker = ImageView(this).apply {
            setImageResource(R.drawable.ic_light_mode_24)
            drawable.mutate().setTint(WARM)
            background = roundedBackground(Color.argb(82, 255, 200, 104), Color.argb(190, 255, 215, 132), dp(28).toFloat())
            setPadding(dp(11), dp(11), dp(11), dp(11))
            alpha = 0.9f
            isClickable = false
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        }
        root.addView(lightMarker, FrameLayout.LayoutParams(dp(48), dp(48)))
    }

    private fun addObservationPanel(root: FrameLayout) {
        telemetryPanel = text(observationCopy(), 10f, Typeface.MONOSPACE).apply {
            setTextColor(Color.rgb(222, 229, 226))
            setPadding(dp(16), dp(13), dp(16), dp(13))
            background = roundedBackground(Color.argb(224, 3, 8, 13), BORDER, dp(16).toFloat())
            visibility = View.GONE
            elevation = dp(9).toFloat()
            contentDescription = "Live native simulation telemetry"
        }
        root.addView(
            telemetryPanel,
            FrameLayout.LayoutParams(dp(420), ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP or Gravity.END).apply {
                topMargin = dp(78)
                marginEnd = dp(26)
            },
        )
    }

    private fun addModelBadge(root: FrameLayout) {
        val stack = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.END
        }
        val causal = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(dp(18), 0, dp(18), 0)
            background = roundedBackground(Color.argb(214, 5, 9, 14), BORDER, dp(22).toFloat())
            contentDescription = "Environment field to sensation to body causal loop"
        }
        causal.addView(causalWord("FIELD", MINT))
        causal.addView(causalArrow())
        causal.addView(causalWord("SENSE", IVORY))
        causal.addView(causalArrow())
        causal.addView(causalWord("BODY", CORAL))
        stack.addView(causal, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(38)))
        stack.addView(
            text(
                if (headTouch) "STEP 98 · HEAD TOUCH · SEED 0"
                else if (continuous) "CONTINUOUS · ODOR A $gradientLabel"
                else if (direction != 0) "TRAINING PROBE · ODOR $odorName $gradientLabel"
                else if (researchDirectory != null) "STEP 98 · MuJoCo · SEED 0"
                else "REDUCED MODEL · release_validated=false",
                8f, Typeface.MONOSPACE,
            ).apply {
                setTextColor(MUTED)
                letterSpacing = 0.11f
                gravity = Gravity.END or Gravity.CENTER_VERTICAL
            },
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(28)),
        )
        root.addView(
            stack,
            FrameLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.END or Gravity.BOTTOM).apply {
                marginEnd = dp(28)
                bottomMargin = dp(16)
            },
        )
    }

    private fun toolCard(
        label: String,
        icon: Int,
        selected: Boolean,
        enabled: Boolean,
        description: String,
    ): TextView =
        text(label, 11f, Typeface.create("sans-serif-medium", Typeface.NORMAL)).apply {
            setTextColor(if (selected) MINT else IVORY)
            letterSpacing = 0.14f
            gravity = Gravity.CENTER
            setPadding(dp(8), dp(18), dp(8), dp(14))
            setCompoundDrawablesWithIntrinsicBounds(0, icon, 0, 0)
            compoundDrawablePadding = dp(12)
            compoundDrawables[1]?.mutate()?.setTint(if (selected) MINT else Color.rgb(182, 179, 169))
            background =
                if (selected) {
                    roundedBackground(Color.argb(88, 28, 77, 74), MINT_DARK, dp(22).toFloat())
                } else {
                    null
                }
            isClickable = enabled
            isFocusable = enabled
            isEnabled = enabled
            alpha = if (enabled) 1f else 0.48f
            contentDescription = description
        }

    private fun setLightField(x: Float, y: Float) {
        lightX = x.coerceIn(0.16f, 0.96f)
        lightY = y.coerceIn(0.14f, 0.90f)
        lateralGradient = ((lightX - 0.5f) * 12_000.0).coerceIn(-6000.0, 6000.0)
        verticalGradient = ((0.5f - lightY) * 12_000.0).coerceIn(-6000.0, 6000.0)
        publishField()
        (lightMarker?.parent as? FrameLayout)?.let(::positionLightMarker)
        toolMessage?.apply {
            text = String.format(
                Locale.US,
                "FIELD  Y %+.0f · Z %+.0f",
                lateralGradient,
                verticalGradient,
            )
            setTextColor(MINT)
        }
    }

    private fun positionLightMarker(root: FrameLayout) {
        val marker = lightMarker ?: return
        marker.x = lightX * root.width - marker.width * 0.5f
        marker.y = lightY * root.height - marker.height * 0.5f
    }

    private fun publishField() {
        surface?.setPhysicalFieldGradients(lateralGradient, verticalGradient)
    }

    // The development graph stays in private app storage and outside the APK.
    private fun checkLocalBrain() {
        val graph = File(filesDir, "step98.olb")
        if (!graph.isFile) return
        brainProbe = "Separate brain check running…"
        Thread {
            val result = try {
                val channels = File(filesDir, "step98.orn")
                val start = System.nanoTime()
                val counts = NativeBridge.nativeBrainProbe(graph.absolutePath)
                val elapsedMs = (System.nanoTime() - start) / 1e6
                String.format(
                    Locale.US,
                    "Separate brain · 24 ms · background only\n" +
                        "%d cells · %d spikes · load + run %.1f ms",
                    counts.size, counts.sum(), elapsedMs,
                ) + if (channels.isFile) odorProbe(graph, channels) else ""
            } catch (error: IllegalStateException) {
                "Separate brain check failed · invalid local graph"
            }
            runOnUiThread {
                if (!isDestroyed && !isFinishing) {
                    brainProbe = result
                    if (observeExpanded) telemetryPanel?.text = observationCopy()
                }
            }
        }.start()
    }

    private fun odorProbe(graph: File, channels: File): String {
        // Fixed sensory fixture, independent of the displayed habitat.
        val samples = DoubleArray(66 * 2)
        var offset = 0
        fun phase(duration: Int, left: Double, right: Double) {
            repeat(duration) {
                samples[offset++] = left
                samples[offset++] = right
            }
        }
        phase(3, 0.5, 0.5)
        phase(15, 1.0, 0.5)
        phase(12, 0.48, 1.0)
        phase(8, 0.1, 0.49)
        phase(18, 0.7, 0.8)
        phase(10, 0.5, 0.5)
        val delivered = NativeBridge.nativeOdorProbe(
            graph.absolutePath, channels.absolutePath, samples,
        )
        val sums = IntArray(5)
        delivered.forEachIndexed { i, count -> sums[i % 5] += count }
        return "\nOdor test · 66 ms · L/R/MDN/dVNC/PDM " + sums.joinToString("/")
    }

    private fun observationCopy(): String =
        if (headTouch) "STEP 98 · HEAD TOUCH · EXPERIMENTAL\n$latestTelemetry"
        else if (continuous) "STEP 98 · CONTINUOUS · ODOR A $gradientLabel · SEED 0\n$latestTelemetry"
        else if (direction != 0) "STEP 98 · ODOR $odorName $gradientLabel · SEED 0 · EXPERIMENTAL\n$latestTelemetry"
        else if (researchDirectory != null) "STEP 98 · UNIFORM ODOR · EXPERIMENTAL\n$latestTelemetry"
        else "REDUCED MODEL · LIVE C++ CLOSED LOOP\n$latestTelemetry\n" +
            String.format(
                Locale.US,
                "light field  Y %+.0f W/m³   Z %+.0f W/m³\n" +
                    "illustrative habitat · no movement command",
                lateralGradient,
                verticalGradient,
            ) + (brainProbe?.let { "\n$it" } ?: "")

    private fun causalWord(value: String, color: Int): TextView =
        text(value, 9f, Typeface.MONOSPACE).apply {
            setTextColor(color)
            letterSpacing = 0.12f
            gravity = Gravity.CENTER
            setPadding(dp(5), 0, dp(5), 0)
        }

    private fun causalArrow(): ImageView =
        ImageView(this).apply {
            setImageResource(android.R.drawable.ic_media_next)
            drawable.mutate().setTint(MUTED)
            setPadding(dp(2), dp(10), dp(2), dp(10))
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        }.also {
            it.layoutParams = LinearLayout.LayoutParams(dp(20), dp(38))
        }

    private fun pageIndicator(): LinearLayout =
        LinearLayout(this).apply {
            gravity = Gravity.CENTER
            contentDescription = "Light tool, page one of three"
            repeat(3) { index ->
                addView(
                    ImageView(this@MainActivity).apply {
                        setImageResource(android.R.drawable.btn_radio)
                        drawable.mutate().setTint(if (index == 0) MINT else MUTED)
                        alpha = if (index == 0) 1f else 0.45f
                        importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
                    },
                    LinearLayout.LayoutParams(dp(16), dp(16)).apply {
                        marginStart = dp(2)
                        marginEnd = dp(2)
                    },
                )
            }
        }

    private fun divider(): View =
        View(this).apply { setBackgroundColor(Color.argb(120, 40, 53, 61)) }

    private fun roundedBackground(fill: Int, stroke: Int, radius: Float): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            setColor(fill)
            setStroke(dp(1), stroke)
            cornerRadius = radius
        }

    private fun text(value: String, sizeSp: Float, face: Typeface): TextView =
        TextView(this).apply {
            text = value
            textSize = sizeSp
            typeface = face
            gravity = Gravity.CENTER_VERTICAL
            includeFontPadding = false
        }

    private fun materializeFixture(name: String): File {
        val directory = File(filesDir, "native-fixtures")
        check(directory.exists() || directory.mkdirs()) {
            "cannot create native fixture directory"
        }
        val target = File(directory, name)
        assets.open(name).use { input ->
            target.outputStream().use { output -> input.copyTo(output) }
        }
        return target
    }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density + 0.5f).toInt()

    companion object {
        private val BLACK = Color.rgb(3, 7, 11)
        private val IVORY = Color.rgb(230, 225, 215)
        private val MINT = Color.rgb(99, 215, 202)
        private val MINT_DARK = Color.rgb(41, 112, 105)
        private val CORAL = Color.rgb(235, 116, 124)
        private val WARM = Color.rgb(255, 204, 118)
        private val MUTED = Color.rgb(133, 137, 137)
        private val BORDER = Color.rgb(33, 45, 53)
    }
}

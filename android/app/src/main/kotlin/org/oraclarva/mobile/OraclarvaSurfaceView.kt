package org.oraclarva.mobile

import android.content.Context
import android.opengl.GLSurfaceView
import android.view.MotionEvent

internal class OraclarvaSurfaceView(
    context: Context,
    repeatFixturePath: String,
    spatialFixturePath: String,
    researchDirectory: java.io.File?,
    direction: Int,
    odorB: Boolean,
    headTouch: Boolean,
    continuous: Boolean,
    telemetry: (String) -> Unit,
    private val lightFieldTouch: (Float, Float) -> Unit,
    indexed: IndexedBackend? = null,
) : GLSurfaceView(context) {
    private val isResearch = researchDirectory != null
    private val oraclarvaRenderer = OraclarvaRenderer(
        context.applicationContext,
        repeatFixturePath,
        spatialFixturePath,
        researchDirectory,
        direction,
        odorB,
        headTouch,
        continuous,
        telemetry,
        indexed,
    )

    init {
        setEGLContextClientVersion(3)
        setPreserveEGLContextOnPause(false)
        setRenderer(oraclarvaRenderer)
        renderMode = RENDERMODE_CONTINUOUSLY
        contentDescription = if (headTouch) "Step 98 head touch at 12 seconds"
        else if (continuous) "Step 98 continuous training and odor A probe, Y direction $direction"
        else if (direction != 0) "Step 98 conditioned odor ${if (odorB) "B" else "A"} probe, Y direction $direction"
        else if (researchDirectory != null) "Step 98 simulation in a uniform odor field"
        else "Habitat simulation. Drag to move the physical light field."
        isFocusable = true
        if (researchDirectory == null) setOnTouchListener { _, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN,
                MotionEvent.ACTION_MOVE,
                -> {
                    val normalizedX = (event.x / width.coerceAtLeast(1)).coerceIn(0f, 1f)
                    val normalizedY = (event.y / height.coerceAtLeast(1)).coerceIn(0f, 1f)
                    lightFieldTouch(normalizedX, normalizedY)
                    true
                }

                MotionEvent.ACTION_UP -> {
                    performClick()
                    true
                }

                else -> false
            }
        }
    }

    fun setPhysicalFieldGradients(lateralWM3: Double, verticalWM3: Double) {
        oraclarvaRenderer.setPhysicalFieldGradients(lateralWM3, verticalWM3)
    }

    fun pulsePosteriorContact() {
        queueEvent(oraclarvaRenderer::pulsePosteriorContact)
    }

    fun setSimulationPaused(paused: Boolean) {
        oraclarvaRenderer.setSimulationPaused(paused)
    }

    override fun performClick(): Boolean {
        super.performClick()
        return true
    }

    override fun onPause() {
        if (isResearch) oraclarvaRenderer.pauseResearch()
        else queueEvent(oraclarvaRenderer::release)
        super.onPause()
    }

    override fun onResume() {
        if (isResearch) oraclarvaRenderer.resumeResearch()
        super.onResume()
    }

    fun destroyResearch() {
        if (isResearch) oraclarvaRenderer.destroyResearch()
    }
}

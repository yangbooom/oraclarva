from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def test_live_learning_scope():
    header = (ROOT/"native/mobile_continuous.hpp").read_text()
    bridge = (ROOT/"android/app/src/main/cpp/research_bridge.cpp").read_text()
    mobile = ROOT/"android/app/src/main/kotlin/org/oraclarva/mobile"
    assert "nativeResearchCreateContinuous" in bridge
    assert "nativeResearchCreateContinuous" in (mobile/"ResearchOrganism.kt").read_text()
    assert "Continuous" in (mobile/"MainActivity.kt").read_text()
    assert "38000" in (mobile/"OraclarvaRenderer.kt").read_text()
    assert "ConditionBeforeProbe" not in header and "ResetTrial" not in header
    assert "restore" not in header.lower() and "restore" not in bridge.lower()
    assert "research_continuous.cpp" not in (ROOT/"android/app/src/main/cpp/CMakeLists.txt").read_text()


def test_live_frame_guard_precedes_gl_and_isolated_replay():
    app = ROOT/"android/app/src"
    renderer = (app/"main/kotlin/org/oraclarva/mobile/OraclarvaRenderer.kt").read_text()
    replay = (app/"debug/kotlin/org/oraclarva/mobile/IndexedPlaybackActivity.kt").read_text()
    assert renderer.index("it.advance(ticks)") < renderer.index("it.frame.verifyResearchFrame(expectedTick)") < renderer.index("draw(it.frame)")
    assert "LIVE JNI" in renderer and "indexed98.bin" not in renderer
    assert "SAVED REPLAY" in replay and "NativeBridge" not in replay and "ResearchOrganism" not in replay


def test_indexed_live_selection_isolated_from_records_and_native_training():
    app = ROOT/"android/app/src"
    package = "kotlin/org/oraclarva/mobile"
    live = (app/"debug"/package/"IndexedLiveActivity.kt").read_text()
    main = (app/"main"/package/"MainActivity.kt").read_text()
    renderer = (app/"main"/package/"OraclarvaRenderer.kt").read_text()
    loader = (app/"main"/package/"ResearchOrganism.kt").read_text()
    jni = (app/"main/cpp/indexed_bridge.cpp").read_text()
    assert "Live indexed" in main and "IndexedLiveActivity" in main
    assert "indexed98.bin" not in live and "IndexedPlayback" not in live
    assert all("IndexedProbe."+name in live for name in ("openVerified","liveAdvance","liveClose"))
    assert 'ResearchLoad(researchDirectory, direction, odorB, continuous, indexed)' in renderer
    assert '"/indexed/${it.group}"' in renderer
    assert "if (indexed != null) indexed.create(" in loader
    assert "if (indexed != null) indexed.destroy(handle)" in loader
    assert "core.state[1]+steps>20000" in jni and "core.loop.Step(" in jni and "core.Read()" in jni
    assert "ConditionBeforeProbe" not in jni


def test_live_clock_starts_after_async_model_handoff():
    renderer = (ROOT/"android/app/src/main/kotlin/org/oraclarva/mobile/OraclarvaRenderer.kt").read_text()
    draw = renderer.split("override fun onDrawFrame", 1)[1].split("fun release()", 1)[0]
    assert draw.index("job.poll()") < draw.index("research?.let") < draw.index("researchClock.next(")
    assert draw.index("researchClock.next(") < draw.index("it.advance(ticks)") < draw.index("researchClock.measured(")
    assert draw.index("draw(it.frame)") < draw.index("accumulatorS +=")
    assert "researchClock = ResearchDisplayClock()" in renderer.split("override fun onSurfaceCreated", 1)[1]


def test_live_jni_timing_excludes_frame_validation_and_draw():
    renderer = (ROOT/"android/app/src/main/kotlin/org/oraclarva/mobile/OraclarvaRenderer.kt").read_text()
    order = ["val advanceStart =", "it.advance(ticks)", "researchClock.recordAdvance(",
             "it.frame.verifyResearchFrame(", "draw(it.frame)", "researchClock.takeTiming()"]
    offsets = [renderer.index(token) for token in order]
    assert offsets == sorted(offsets)


def test_live_cast_preserves_both_sides_and_legacy_union():
    app = ROOT/"android/app/src/main"
    renderer = (app/"kotlin/org/oraclarva/mobile/OraclarvaRenderer.kt").read_text()
    assert "frame.castLabel()" in renderer
    assert "castWindow.describe(frame)" in renderer
    assert "castWindow = CastWindow()" in renderer.split("override fun onSurfaceCreated", 1)[1]
    assert renderer.index("if (intervalS < 0.25) return") < renderer.index("castWindow.describe(frame)")
    assert "row[45] = frame.cast[0] || frame.cast[1]" in (ROOT/"native/research_loop.hpp").read_text()
    for name in ("indexed_bridge.cpp", "research_bridge.cpp"):
        bridge = (app/"cpp"/name).read_text()
        order = ["ResearchRecord::ValidOutput", "core.RecordEvents(row, core.loop.last_cast())",
                 "core.Read()", "core.WriteRecord("]
        positions = [bridge.index(item) for item in order]
        assert positions == sorted(positions)


def test_research_camera_projects_anatomical_left_up_at_rest():
    """Static signed coordinate audit, no model instantiation or graphics context."""
    import math
    import re
    import xml.etree.ElementTree as ET

    import numpy as np
    import pytest

    app = ROOT/"android/app/src/main"
    renderer = (app/"kotlin/org/oraclarva/mobile/OraclarvaRenderer.kt").read_text()
    assert "if (fullBody) WORLD_SCALE else" in renderer
    assert "Matrix.multiplyMM(viewModel, 0, view, 0, model, 0)" in renderer
    assert "Matrix.multiplyMM(mvp, 0, projection, 0, viewModel, 0)" in renderer
    assert "gl_Position = uMvp * vec4(aPosition, 1.0)" in renderer

    def args(method):
        line = next(line for line in renderer.splitlines() if f"Matrix.{method}(" in line)
        return [float(n) for n in re.findall(r"(-?[0-9.]+)f\b", line)]

    eye, target, up = np.array(args("setLookAtM")).reshape(3, 3)
    angle, x, y, z = args("rotateM")
    assert (x, y, z) == (0., 1., 0.)
    angle = math.radians(angle)
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    forward = (target-eye)/np.linalg.norm(target-eye)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    screen = np.stack([right, np.cross(right, forward)]) @ rotation
    assert "Matrix.orthoM(projection, 0, -1.35f * aspect, 1.35f * aspect, -1.35f, 1.35f" in renderer
    assert "sign = -1.0 if side == \"left\" else 1.0" in (ROOT/"src/oraclarva/mujoco_body.py").read_text()
    assert "(left ? -1.0 : 1.0) * rest_head_width_" in (ROOT/"native/mobile_mujoco.cpp").read_text()
    # OpenGL +screen Y is up. Local -Y is left at rest, not screen-left.
    assert (screen @ [0, -1, 0])[1] > 0
    assert (screen @ [0, 1, 0])[1] < 0
    assert (screen @ [-1, 0, 0])[0] > 0
    # A 180 degree yaw reverses the projection but never relabels the neuron.
    assert (screen @ np.diag([-1, -1, 1]) @ [0, -1, 0])[1] < 0

    path = ROOT/"data/local/research98/seed0/body.xml"
    if not path.exists():
        pytest.skip("requires exported seed 0 body")
    xml = ET.parse(path)
    for side, sign in (("left", -1), ("right", 1)):
        sites = [float(t.attrib["pos"].split()[1]) for t in xml.iter("site")
                 if "_"+side+"_" in t.get("name", "")]
        assert len(sites) == 460 and all(sign*v > 0 for v in sites)
    n1 = xml.find(".//body[@name='n0']/body[@name='n1']")
    assert (screen @ np.fromstring(n1.get("pos"), sep=" "))[0] < 0



def test_continuous_options_use_loader_eligibility():
    mobile = ROOT/"android/app/src/main/kotlin/org/oraclarva/mobile"
    menu = (mobile/"MainActivity.kt").read_text()
    loader = (mobile/"ResearchOrganism.kt").read_text()
    assert "continuousEligible(condition, NativeBridge.nativeSpecializedAvailable()," in menu
    assert menu.index("if (canObserveContinuous)") < menu.index("Continuous · 18 s")
    assert "check(continuousEligible(condition, specialized, bundleHash))" in loader
    assert "researchManifestHash(contents)" in menu and "researchManifestHash(contents)" in loader


def test_research_activity_pause_retains_and_destroy_releases():
    app = ROOT/"android/app/src"
    pkg = "kotlin/org/oraclarva/mobile"
    surface = (app/"main"/pkg/"OraclarvaSurfaceView.kt").read_text()
    renderer = (app/"main"/pkg/"OraclarvaRenderer.kt").read_text()
    for mode, name in (("main", "MainActivity.kt"), ("debug", "IndexedLiveActivity.kt")):
        activity = (app/mode/pkg/name).read_text()
        assert "surface?.destroyResearch()" in activity.split("override fun onDestroy()", 1)[1]
    assert "if (isResearch) oraclarvaRenderer.pauseResearch()" in surface
    assert "else queueEvent(oraclarvaRenderer::release)" in surface
    assert "if (isResearch) oraclarvaRenderer.resumeResearch()" in surface
    assert "lifecycle.frame" in renderer and "lifecycle.surface" in renderer
    assert "lifecycle.destroy" in renderer
    assert "research?.adopt()" in renderer


def test_live_indexed_off_uses_original_graph_and_same_body():
    app = ROOT/"android/app/src"
    pkg = "kotlin/org/oraclarva/mobile"
    main = (app/"main"/pkg/"MainActivity.kt").read_text()
    live = (app/"debug"/pkg/"IndexedLiveActivity.kt").read_text()
    loader = (app/"main"/pkg/"ResearchOrganism.kt").read_text()
    probe = (app/"debug/java/org/oraclarva/mobile/IndexedProbe.java").read_text()
    assert 'for (group in listOf("A+", "B+", "off"))' in main
    assert 'if (group == "off") null else assets.open' in live
    assert 'indexed.group in setOf("A+", "B+", "off")' in loader
    assert all("indexedLabel(" in source for source in (main, live, loader))
    assert probe.index("prepareLive(source,out,odorB,group,graph)") < probe.index("handle = liveOpen(")


def test_idle_gl_redraw_reuses_only_verified_research_frames():
    renderer = (ROOT/"android/app/src/main/kotlin/org/oraclarva/mobile/OraclarvaRenderer.kt").read_text()
    body = renderer.split("researchClock.refresh(ticks) {", 1)[1]
    refresh, redraw = body.split("} catch (error: IllegalStateException)", 1)
    assert refresh.index("it.advance(ticks)") < refresh.index("it.frame.verifyResearchFrame(expectedTick)")
    assert "draw(it.frame)" not in refresh
    assert redraw.index("draw(it.frame)") < redraw.index("updateTelemetry(now, it.frame)")


def test_fixed_topology_is_only_cached_for_research():
    mobile = ROOT/"android/app/src/main/kotlin/org/oraclarva/mobile"
    renderer = (mobile/"OraclarvaRenderer.kt").read_text()
    setup = renderer.split("private fun allocateBuffers", 1)[1].split("private fun draw(", 1)[0]
    assert "MeshIndices(frame.indices, fixed = researchDirectory != null)" in setup
    draw = renderer.split("private fun draw(", 1)[1].split("private fun drawBackground", 1)[0]
    assert "indexBuffer?.forDraw(frame.indices)" in draw
    assert "indices.put(" not in draw and "GLES30.glDrawElements(" in draw
    organism = (mobile/"ResearchOrganism.kt").read_text()
    advance = organism.split("fun advance(steps: Int)", 1)[1].split("override fun close()", 1)[0]
    assert "frame.indices" not in advance


def test_indexed_background_joins_before_handle_release():
    app = ROOT/"android/app/src"
    pkg = "kotlin/org/oraclarva/mobile"
    main = (app/"main"/pkg/"MainActivity.kt").read_text()
    live = (app/"debug"/pkg/"IndexedLiveActivity.kt").read_text()
    loader = (app/"main"/pkg/"ResearchOrganism.kt").read_text()
    renderer = (app/"main"/pkg/"OraclarvaRenderer.kt").read_text()
    assert 'trial.putExtra("async", mode)' in main and 'getIntExtra("async", 0) == 1' in live
    assert "indexed?.takeIf { it.asynchronous }" in loader
    assert loader.index("publisher?.close()") < loader.index("indexed.destroy(handle)")
    assert "research?.publisher?.pause()" in renderer.split("fun pauseResearch()", 1)[1].split("fun resumeResearch()", 1)[0]
    branch = renderer.split("if (publisher != null)", 1)[1].split("// Cap work", 1)[0]
    assert branch.index("publisher.read(") < branch.index("draw(published)") < branch.rindex("return@frame")

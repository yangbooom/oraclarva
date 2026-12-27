"""Offline Kotlin compiler check. Only explicit pacing flags start a host JNI trial."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from build_android_host_bridge import ROOT, jdk_home

# Only used when no local Android 36 platform exists. Never packaged or executed.
STUBS = {
    "app": """package android.app
import android.os.Bundle
import java.io.File
class Intent {
    fun getStringExtra(name: String): String? = TODO()
    fun getIntExtra(name: String, defaultValue: Int): Int = TODO()
}
open class Activity {
    val resources: Any get() = TODO()
    val intent: Intent get() = TODO()
    val cacheDir: File get() = TODO()
    val filesDir: File get() = TODO()
    fun runOnUiThread(action: () -> Unit) {}
    open fun onPause() {}
    open fun onResume() {}
    open fun onDestroy() {}
    open fun onCreate(savedInstanceState: Bundle?) {}
    val assets: Assets get() = TODO()
    fun finish() {}
    fun setContentView(view: android.view.View) {}
    companion object { const val RESULT_OK = -1; const val RESULT_CANCELED = 0 } }
class Assets { fun open(path: String): java.io.InputStream = TODO() }
open class Instrumentation {
    open fun onCreate(arguments: Bundle?) {}
    open fun onStart() {}
    fun start() {}
    fun finish(code: Int, results: Bundle) {}
    val targetContext: Context get() = TODO()
}
class Context {
    val assets: Assets get() = TODO()
    val filesDir: File get() = TODO()
    val packageManager: Manager get() = TODO()
    val packageName: String get() = TODO()
    val applicationInfo: ApplicationInfo get() = TODO()
}
class ApplicationInfo { val sourceDir: String get() = TODO() }
class Manager { fun getPackageInfo(name: String, flags: Int): Info = TODO() }
class Info { val versionName: String? get() = TODO() }
""",
    "os": """package android.os
class Bundle {
    fun getString(key: String, defaultValue: String): String = TODO()
    fun putString(key: String, value: String) {}
}
object Build {
    const val MODEL = ""; const val MANUFACTURER = ""; const val FINGERPRINT = ""
    object VERSION { const val SDK_INT = 36; const val RELEASE = "" }
}
object Debug {
    class MemoryInfo { val totalPss: Int get() = TODO() }
    fun getMemoryInfo(info: MemoryInfo) {}
    fun getNativeHeapAllocatedSize(): Long = TODO()
}
object SystemClock { fun elapsedRealtimeNanos(): Long = TODO()
    fun uptimeMillis(): Long = TODO()
}
""",
    "widget": """package android.widget
import android.view.View
import android.app.Activity
class LinearLayout(activity: Activity): View(activity) {
    var orientation: Int = 0
    fun addView(child: View) {}
    companion object { const val VERTICAL = 1 }
}
class FrameLayout(activity: Activity): View(activity) {
    class LayoutParams(width: Int, height: Int)
    fun addView(child: View, params: LayoutParams? = null) {}
}
class TextView(activity: Activity): View(activity) {
    var text: String = ""
    var textSize: Float = 0f
    fun setPadding(a: Int, b: Int, c: Int, d: Int) {}
    fun setTextColor(color: Int) {}
    fun setBackgroundColor(color: Int) {}
}
""",
    "content": """package android.content
typealias Context = android.app.Activity
""",
    "egl": """package javax.microedition.khronos.egl
interface EGLConfig
""",
    "gl": """package javax.microedition.khronos.opengles
interface GL10
""",
    "opengl": """package android.opengl
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
class GLSurfaceView(activity: android.app.Activity) : android.view.View(activity) {
    interface Renderer {
        fun onSurfaceCreated(gl: GL10?, config: EGLConfig?)
        fun onSurfaceChanged(gl: GL10?, width: Int, height: Int)
        fun onDrawFrame(gl: GL10?)
    }
    fun setRenderer(renderer: Renderer) {}
    fun setEGLContextClientVersion(value: Int) {}
    fun onPause() {}
    fun onResume() {}
}
object GLUtils { fun texImage2D(vararg args:Any) {} }
""",
    "graphics": """package android.graphics
object BitmapFactory { fun decodeResource(resources:Any, id:Int): Bitmap = TODO() }
class Bitmap { val width=0; val height=0; fun recycle() {} }
class Paint(flags: Int) {
    var color: Int = 0
    var textSize: Float = 0f
    companion object { const val ANTI_ALIAS_FLAG = 1 }
}
class Canvas {
    fun drawColor(color: Int) {}
    fun save() {}
    fun restore() {}
    fun translate(x: Float, y: Float) {}
    fun scale(x: Float, y: Float) {}
    fun drawText(value: String, x: Float, y: Float, paint: Paint) {}
    fun drawCircle(x: Float, y: Float, radius: Float, paint: Paint) {}
}
""",
    "view": """package android.view
open class View(context: android.app.Activity) {
    var contentDescription: String = ""
    val height: Int = 0
    val width: Int = 0
    fun setOnClickListener(listener: (View) -> Unit) {}
    fun invalidate() {}
    fun postInvalidateOnAnimation() {}
    open fun onDraw(canvas: android.graphics.Canvas) {}
}
""",
    "json": """package org.json
class JSONArray(array: Any)
class JSONObject(text: String = "") {
    fun put(key: String, value: Any?): JSONObject = TODO()
    fun getInt(key: String): Int = TODO()
    fun getString(key: String): String = TODO()
    fun getJSONObject(key: String): JSONObject = TODO()
    fun length(): Int = TODO()
}
""",
}


def check(playback_check=False, jni_abi=None, pacing=None, async_physics=False, square_pacing=None):
    app = ROOT/"android/app/src"
    pkg = "org.oraclarva.mobile"
    rel = Path(*pkg.split("."))
    instrument = ET.parse(app/"debug/AndroidManifest.xml").find("instrumentation")
    prefix = "{http://schemas.android.com/apk/res/android}"
    if (instrument is None or instrument.get(prefix+"name") != pkg+".ResearchBenchmark"
            or instrument.get(prefix+"targetPackage") != pkg):
        raise ValueError("Unexpected instrumentation entry point")
    cache = Path(os.getenv("GRADLE_USER_HOME") or ROOT/"data/local/gradle-cache")
    lib = next((cache/"wrapper/dists/gradle-9.5.0-bin").glob("*/gradle-9.5.0/lib"), None)
    if not lib or not (lib/"kotlin-compiler-embeddable-2.3.20.jar").exists():
        raise RuntimeError("Local Gradle 9.5.0 with embedded Kotlin 2.3.20 required")
    sdk = Path(os.getenv("ANDROID_HOME") or os.getenv("ANDROID_SDK_ROOT") or Path.home()/"Library/Android/sdk")
    platform = sdk/"platforms/android-36/android.jar"
    jdk = jdk_home()/"bin"
    sources = [app/"main/kotlin"/rel/(name+".kt") for name in
               ("NativeBridge", "NativeOrganism", "ResearchOrganism", "ContinuousObservation", "ModelSelection")]
    for name in ("ResearchBenchmark","SquareFrames","SquareViewActivity","IndexedPlayback","IndexedPlaybackActivity","IndexedLiveActivity"):
        sources.append(app/"debug/kotlin"/rel/(name+".kt"))
    sources.append(ROOT/"tools/android_host_bridge"/rel/"SquareFramesProbe.kt")
    sources.append(ROOT/"tools/android_host_bridge"/rel/"SquarePacingProbe.kt")
    sources.append(ROOT/"tools/android_host_bridge"/rel/"IndexedPacingProbe.kt")
    sources.append(ROOT/"tools/android_host_bridge"/rel/"PlaybackProbe.kt")
    sources.append(ROOT/"tools/android_host_bridge"/rel/"ContinuousObservationProbe.kt")
    renderer = app/"main/kotlin"/rel/"OraclarvaRenderer.kt"
    sources.append(renderer)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        resources = root/"Resources.kt"
        resources.write_text("package "+pkg+"\nobject R { object drawable { const val habitat_plate = 1 } }")
        sources.append(resources)
        java, kotlin = root/"java", root/"kotlin"
        java.mkdir()
        subprocess.run([jdk/"javac", "--release", "17", "-d", java,
                        *sorted((app/"debug/java"/rel).glob("*.java"))], check=True)
        cp = [java, lib/"kotlin-stdlib-2.3.20.jar"]
        if platform.is_file():
            cp.append(platform)
        else:
            # GL is never executed. Stub only its constants and external entry points,
            # so the real Kotlin renderer and Debug view are type-checked together.
            import re
            api = root/"GLCalls.kt"
            code = renderer.read_text()
            with api.open("w") as f:
                print("package android.opengl",file=f)
                for owner in ("GLES30","Matrix"):
                    print("object "+owner+" {",file=f)
                    for name in sorted(set(re.findall(r"\b"+owner+r"\.(\w+)",code))):
                        if name.startswith("GL_"):
                            print("const val "+name+" = 1",file=f)
                        else:
                            print("fun "+name+"(vararg args:Any): Int = TODO()",file=f)
                    print("}",file=f)
            sources.append(api)
            for key, text in STUBS.items():
                file = root/(key+".kt")
                file.write_text(text)
                sources.append(file)
        # Use the actual surface constructor, with no renderer or GL execution.
        surface = (app/"main/kotlin"/rel/"OraclarvaSurfaceView.kt").read_text()
        signature = surface[surface.index("internal class OraclarvaSurfaceView("):surface.index(") : GLSurfaceView")]
        stub = root/"Surface.kt"
        context = "android.content.Context" if platform.is_file() else "android.app.Activity"
        stub.write_text(f"package {pkg}\nimport {context} as Context\n" + signature +
                        ") : android.view.View(context) { fun onPause() {}\nfun onResume() {}\nfun destroyResearch() {} }")
        sources.append(stub)
        subprocess.run([jdk/"java", "-XX:ActiveProcessorCount=1", "-cp", lib/"*",
                        "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler", "-no-stdlib", "-no-reflect",
                        "-jvm-target", "17", "-classpath", os.pathsep.join(map(str, cp)),
                        "-d", kotlin, *sources], check=True)
        digest_lists = []
        for schema, folder in enumerate(("research98/seed0", "conditioning98/android/seed0",
                                         "conditioning98/android-dual/seed0"), 1):
            directory = ROOT/"data/local"/folder
            if not (directory/"manifest.json").is_file():
                continue
            manifest = json.loads((directory/"manifest.json").read_text())
            if manifest["schema"] != schema:
                raise ValueError(f"Unexpected local schema for {folder}")
            rows = [f"{name} {digest}" for name, digest in manifest["files"].items()]
            digest_list = root/f"schema{schema}.txt"
            digest_list.write_text("\n".join([str(schema), str(directory.resolve()), *rows]))
            digest_lists.append(digest_list)
        subprocess.run([jdk/"java", "-cp", os.pathsep.join(map(str, [kotlin, *cp])),
                        pkg+".ContinuousObservationProbeKt", *digest_lists], check=True)
        subprocess.run([jdk/"java", "-cp", os.pathsep.join(map(str, [kotlin, *cp])),
                        pkg+".SquareFramesProbeKt"], check=True)
        if playback_check:
            from export_indexed_playback import encode
            playback = root/"comparison.bin"
            playback.write_bytes(encode())
            output = subprocess.check_output([jdk/"java","-cp",os.pathsep.join(map(str,[kotlin,*cp])),
                                              pkg+".PlaybackProbeKt",playback],text=True)
            expected = [(-408.04,"4/4/4/4/4/43"),(-412.30,"4/4/4/4/4/39"),(-360.86,"3/3/3/3/3/41")]
            for row, (y, spikes) in zip(output.splitlines(), expected, strict=True):
                pos, counts, cast = row.split()
                if round(float(pos),2)!=y or counts!=spikes or float(cast)!=1:
                    raise ValueError("Indexed replay endpoint differs from recorded trajectory")
        code = subprocess.check_output([jdk/"javap", "-c", "-p", "-classpath", kotlin,
                                        pkg+".ResearchBenchmark"], text=True)
        calls = ["SquareProbe.measure", "IndexedProbe.measureLive", "MatchedTraining.retention", "MatchedTraining.measure", "LearningClock.measure", "ResearchLearningParity.actuationActive",
                 "ResearchLearningParity.denseDerivativeActive",
                 "ResearchLearningParity.snapshot", "ResearchOrganism.advance",
                 "ResearchLearningParity.summarize", "ResearchLearningParity.snapshotDigest", "LearningClock.json"]
        if any(call not in code for call in calls):
            raise ValueError("Missing compiled debug call")
        if pacing:
            from indexed_pacing import measure
            paced = measure(jdk/"java", os.pathsep.join(map(str, [kotlin, *cp])), root, *pacing, async_physics=async_physics)
        if square_pacing:
            from square_pacing import measure as measure_square
            square = measure_square(jdk/"java", os.pathsep.join(map(str,[kotlin,*cp])), *square_pacing, async_physics=async_physics)
        if jni_abi:
            from check_android_jni_abi import verify
            counts = verify(jni_abi.resolve(), jdk, kotlin, root, app/"debug/java"/rel)
    return dict(model_schemas_checked=len(digest_lists), **({"square_pacing": square} if square_pacing else {}), **({"indexed_pacing": paced} if pacing else {}), **({"jni_abi": counts} if jni_abi else {}), kotlin="2.3.20", platform="android-36" if platform.is_file() else "declaration stubs",
                agp_cached=any((cache/"caches/modules-2/files-2.1/com.android.tools.build/gradle/9.3.0").glob("*/gradle-9.3.0.jar")),
                sdk_cmake=(sdk/"cmake/3.28.3/bin/cmake").is_file(),
                ndk=any((sdk/"ndk").glob("*/source.properties")), adb=(sdk/"platform-tools/adb").is_file(),
                compiled_calls=calls)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--playback",action="store_true",help="Read three saved indexed trajectories in Kotlin")
    parser.add_argument("--jni-abi", type=Path, help="Trusted local all-options host Debug CMake directory")
    parser.add_argument("--indexed-pacing", nargs=3, type=Path, metavar=("BUILD", "REFERENCE", "OUT"),
                        help="Run one real 20s host indexed trial on a 60 Hz clock and save timing")
    parser.add_argument("--square-pacing", nargs=4, metavar=("BUILD","KEY","ODOR","OUT"),
                        help="Run one real 11 s SquareFrames host trial against BUILD/series at 60 Hz")
    parser.add_argument("--async-physics", action="store_true", help="Select the indexed publication worker")
    args = parser.parse_args()
    if args.async_physics and not (args.indexed_pacing or args.square_pacing):
        parser.error("--async-physics requires --indexed-pacing or --square-pacing")
    square = None
    if args.square_pacing:
        if args.indexed_pacing:
            parser.error("select a single timing experiment")
        build, key, odor, output = args.square_pacing
        square = Path(build), key, odor, Path(output)
    print(json.dumps(check(args.playback, args.jni_abi, args.indexed_pacing, args.async_physics, square), indent=2))

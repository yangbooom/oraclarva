plugins {
    id("com.android.application")
}

val optionalMujocoRoot = providers.gradleProperty("oraclarvaMujocoRoot").orNull

val matchedDebug = providers.gradleProperty("oraclarvaMatchedDebug")
    .map { it.toBooleanStrict() }.orElse(false)

val indexedDebug = providers.gradleProperty("oraclarvaIndexedDebug")
    .map { it.toBooleanStrict() }.orElse(false)

val squareDebug = providers.gradleProperty("oraclarvaSquareDebug")
    .map { it.toBooleanStrict() }.orElse(false)

val indexedDenseDebug = providers.gradleProperty("oraclarvaIndexedDenseDebug")
    .map { it.toBooleanStrict() }.orElse(false)

val denseDerivativeDebug = providers.gradleProperty("oraclarvaDenseDerivativeDebug")
    .map { it.toBooleanStrict() }.orElse(false)

val actuationDebug = providers.gradleProperty("oraclarvaActuationDebug")
    .map { it.toBooleanStrict() }.orElse(false)

val specializedDebug = providers.gradleProperty("oraclarvaSpecializedDebug")
    .map { it.toBooleanStrict() }.orElse(false)

android {
    namespace = "org.oraclarva.mobile"
    compileSdk = 36

    defaultConfig {
        applicationId = "org.oraclarva.mobile"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "0.1-stage10"

        ndk {
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
        externalNativeBuild {
            cmake {
                arguments += "-DANDROID_STL=c++_static"
                arguments += "-DORACLARVA_MUJOCO_ROOT=${optionalMujocoRoot.orEmpty()}"
            }
        }
    }

    buildTypes {
        getByName("debug") {
            manifestPlaceholders["squareLauncher"] = squareDebug.get().toString()
            externalNativeBuild {
                cmake {
                    arguments += "-DORACLARVA_MATCHED_DEBUG=" + (if (matchedDebug.get()) "ON" else "OFF")
                    arguments += "-DORACLARVA_INDEXED_DENSE_DEBUG=" + (if (indexedDenseDebug.get()) "ON" else "OFF")
                    arguments += "-DORACLARVA_SQUARE_DEBUG=" + (if (squareDebug.get()) "ON" else "OFF")
                    arguments += "-DORACLARVA_INDEXED_DEBUG=" + (if (indexedDebug.get()) "ON" else "OFF")
                    arguments += "-DORACLARVA_DENSE_DERIVATIVE_DEBUG=" + (if (denseDerivativeDebug.get()) "ON" else "OFF")
                    arguments += "-DORACLARVA_ACTUATION_DEBUG=" +
                        (if (actuationDebug.get()) "ON" else "OFF")
                    arguments += "-DORACLARVA_SPECIALIZED_DEBUG=" +
                        (if (specializedDebug.get()) "ON" else "OFF")
                }
            }
        }
        release {
            externalNativeBuild {
                cmake {
                    arguments += "-DORACLARVA_MATCHED_DEBUG=OFF"
                    arguments += "-DORACLARVA_SQUARE_DEBUG=OFF"
                    arguments += "-DORACLARVA_INDEXED_DEBUG=OFF"
                    arguments += "-DORACLARVA_INDEXED_DENSE_DEBUG=OFF"
                    arguments += "-DORACLARVA_DENSE_DERIVATIVE_DEBUG=OFF"
                    arguments += "-DORACLARVA_ACTUATION_DEBUG=OFF"
                    arguments += "-DORACLARVA_SPECIALIZED_DEBUG=OFF"
                }
            }
            isMinifyEnabled = false
            isDebuggable = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.28.3"
        }
    }

    sourceSets {
        getByName("main").assets.srcDir("../../data/parity")
        if (indexedDebug.get()) getByName("debug").assets.srcDir("../../data/local/indexed-playback-assets")
    }
}

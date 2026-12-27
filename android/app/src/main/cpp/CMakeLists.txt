cmake_minimum_required(VERSION 3.22.1)
project(oraclarva_android LANGUAGES CXX)

set(ORACLARVA_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../..")

add_library(
    oraclarva_android
    SHARED
    android_bridge.cpp
    research_bridge.cpp
    "${ORACLARVA_ROOT}/native/mobile_brain.cpp"
    "${ORACLARVA_ROOT}/native/mobile_plasticity.cpp"
    "${ORACLARVA_ROOT}/native/mobile_muscles.cpp"
    "${ORACLARVA_ROOT}/native/lif_core.cpp"
    "${ORACLARVA_ROOT}/native/spatial_controller.cpp"
    "${ORACLARVA_ROOT}/native/repeat_core.cpp"
    "${ORACLARVA_ROOT}/native/mobile_core.cpp"
)

set_source_files_properties("${ORACLARVA_ROOT}/native/mobile_brain.cpp"
    "${ORACLARVA_ROOT}/native/mobile_plasticity.cpp"
    "${ORACLARVA_ROOT}/native/mobile_muscles.cpp"
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_compile_features(oraclarva_android PRIVATE cxx_std_17)
target_compile_definitions(oraclarva_android PRIVATE ORACLARVA_MOBILE_BUILD)
target_compile_options(
    oraclarva_android
    PRIVATE
    -O3
    -Wall
    -Wextra
    -Werror
    -fvisibility=hidden
    -fvisibility-inlines-hidden
)
target_include_directories(
    oraclarva_android
    PRIVATE
    "${ORACLARVA_ROOT}/native"
)

if(ANDROID)
    find_library(log_library log)
    target_link_libraries(oraclarva_android PRIVATE "${log_library}")
endif()

# The normal habitat and brain probes require no MuJoCo installation. A local
# Android SDK build can opt in with -DORACLARVA_MUJOCO_ROOT=/... (see TRACK_C).
set(ORACLARVA_MUJOCO_ROOT "" CACHE PATH "Optional double-precision Android MuJoCo SDK")
if(ORACLARVA_MUJOCO_ROOT)
    set(MJ_LIB "${ORACLARVA_MUJOCO_ROOT}/lib/${ANDROID_ABI}/libmujoco.so")
    if(NOT EXISTS "${MJ_LIB}" OR NOT EXISTS "${ORACLARVA_MUJOCO_ROOT}/include/mujoco/mujoco.h")
        message(FATAL_ERROR "Missing MuJoCo headers or ABI library: ${MJ_LIB}")
    endif()
    add_library(mujoco_android SHARED IMPORTED)
    set_target_properties(mujoco_android PROPERTIES IMPORTED_LOCATION "${MJ_LIB}")
    target_include_directories(oraclarva_android PRIVATE "${ORACLARVA_MUJOCO_ROOT}/include")
    target_sources(oraclarva_android PRIVATE "${ORACLARVA_ROOT}/native/mobile_mujoco.cpp"
        "${ORACLARVA_ROOT}/native/mobile_cast.cpp")
    set_source_files_properties("${ORACLARVA_ROOT}/native/mobile_mujoco.cpp"
        "${ORACLARVA_ROOT}/native/lif_core.cpp" "${ORACLARVA_ROOT}/native/mobile_cast.cpp"
        research_bridge.cpp
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    target_compile_definitions(oraclarva_android PRIVATE ORACLARVA_MUJOCO_PROBE=1)
    target_link_libraries(oraclarva_android PRIVATE mujoco_android)
endif()

# Device validation only. Neither reduced nor standard research builds select these kernels.
option(ORACLARVA_SPECIALIZED_DEBUG "Step 98 experimental debug physics" OFF)
if(ORACLARVA_SPECIALIZED_DEBUG)
    if(NOT ORACLARVA_MUJOCO_ROOT OR NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        message(FATAL_ERROR "Specialized physics requires a Debug build and a MuJoCo root")
    endif()
    target_compile_definitions(oraclarva_android PRIVATE
        ORACLARVA_DEVICE_IMPLICIT_DEBUG=1 ORACLARVA_TEST_TWO_SITE=1 ORACLARVA_TEST_IMPLICIT=1)
    target_compile_options(oraclarva_android PRIVATE -ffp-contract=off)
endif()

option(ORACLARVA_ACTUATION_DEBUG "Experimental continuous-trial actuation" OFF)
if(ORACLARVA_ACTUATION_DEBUG)
    if(NOT ORACLARVA_SPECIALIZED_DEBUG)
        message(FATAL_ERROR "Actuation requires specialized Debug physics")
    endif()
    target_compile_definitions(oraclarva_android PRIVATE ORACLARVA_TEST_ACTUATION=1)
endif()

option(ORACLARVA_DENSE_DERIVATIVE_DEBUG "Continuous Debug dense derivative assembly" OFF)
if(ORACLARVA_DENSE_DERIVATIVE_DEBUG)
    if(NOT ORACLARVA_ACTUATION_DEBUG)
        message(FATAL_ERROR "Dense derivative requires Debug actuation")
    endif()
    target_compile_definitions(oraclarva_android PRIVATE ORACLARVA_TEST_DENSE_DERIVATIVE=1)
endif()

# Separate DSO: never change RNG semantics in training, viewer or continuous trials.
option(ORACLARVA_INDEXED_DEBUG "Fixed-weight indexed retrieval diagnostic" OFF)
if(ORACLARVA_INDEXED_DEBUG)
    if(NOT ORACLARVA_MUJOCO_ROOT OR NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        message(FATAL_ERROR "Indexed retrieval requires Debug and a MuJoCo root")
    endif()
    add_library(oraclarva_indexed SHARED indexed_bridge.cpp)
    foreach(unit mobile_brain mobile_plasticity lif_core mobile_muscles mobile_mujoco mobile_cast)
        target_sources(oraclarva_indexed PRIVATE "${ORACLARVA_ROOT}/native/${unit}.cpp")
    endforeach()
    target_compile_features(oraclarva_indexed PRIVATE cxx_std_17)
    target_include_directories(oraclarva_indexed PRIVATE "${ORACLARVA_ROOT}/native" "${ORACLARVA_MUJOCO_ROOT}/include")
    target_compile_options(oraclarva_indexed PRIVATE -O3 -Wall -Wextra -Werror -ffp-contract=off
        -fvisibility=hidden -fvisibility-inlines-hidden)
    target_compile_definitions(oraclarva_indexed PRIVATE ORACLARVA_PROBE_COUNTER=1 ORACLARVA_PROBE_THIN=1)
    target_link_libraries(oraclarva_indexed PRIVATE mujoco_android)
endif()

option(ORACLARVA_SQUARE_DEBUG "Pinned square98-v1 retrieval instrumentation" OFF)
if(ORACLARVA_SQUARE_DEBUG)
    if(NOT ORACLARVA_INDEXED_DEBUG OR NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        message(FATAL_ERROR "Square retrieval requires indexed Debug")
    endif()
    target_sources(oraclarva_indexed PRIVATE square_bridge.cpp square_live_bridge.cpp)
    target_compile_definitions(oraclarva_indexed PRIVATE ORACLARVA_SQUARE_BODY=1)
endif()

option(ORACLARVA_INDEXED_DENSE_DEBUG "Opt-in specialized physics for indexed live Debug only" OFF)
if(ORACLARVA_INDEXED_DENSE_DEBUG)
    if(NOT ORACLARVA_INDEXED_DEBUG OR NOT CMAKE_BUILD_TYPE STREQUAL "Debug" OR ORACLARVA_HOST_INDEXED_DENSE)
        message(FATAL_ERROR "Indexed live specialization requires isolated indexed Debug")
    endif()
    target_compile_definitions(oraclarva_indexed PRIVATE ORACLARVA_INDEXED_DENSE_DEBUG=1
        ORACLARVA_DEVICE_IMPLICIT_DEBUG=1 ORACLARVA_TEST_TWO_SITE=1 ORACLARVA_TEST_IMPLICIT=1
        ORACLARVA_TEST_ACTUATION=1 ORACLARVA_TEST_DENSE_DERIVATIVE=1)
endif()

option(ORACLARVA_HOST_INDEXED_DENSE "Host-only indexed live parity experiment" OFF)
if(ORACLARVA_HOST_INDEXED_DENSE)
    if(ANDROID OR NOT ORACLARVA_INDEXED_DEBUG)
        message(FATAL_ERROR "Indexed dense experiment requires a host indexed Debug build")
    endif()
    target_compile_definitions(oraclarva_indexed PRIVATE ORACLARVA_HOST_INDEXED_DENSE=1
        ORACLARVA_TEST_TWO_SITE=1 ORACLARVA_TEST_IMPLICIT=1 ORACLARVA_TEST_ACTUATION=1
        ORACLARVA_TEST_DENSE_DERIVATIVE=1)
endif()

option(ORACLARVA_MATCHED_DEBUG "Isolated matched training instrumentation" OFF)
if(ORACLARVA_MATCHED_DEBUG)
    if(NOT ORACLARVA_MUJOCO_ROOT OR NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        message(FATAL_ERROR "Matched training requires research Debug")
    endif()
    target_compile_definitions(oraclarva_android PRIVATE ORACLARVA_MATCHED_DEBUG=1)
    target_sources(oraclarva_android PRIVATE matched_bridge.cpp)
endif()

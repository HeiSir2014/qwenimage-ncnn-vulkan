cmake_policy(SET CMP0091 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

cmake_minimum_required(VERSION 3.18)
project(qwenimage-ncnn-vulkan LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE release CACHE STRING "Choose the type of build" FORCE)
endif()

set(QWENIMAGE_CORE_SOURCES
    image_io.cpp
    disk_cache.cpp
    runtime.cpp
    dupup3d.cpp
    avgdown3d.cpp
    quant_gemm.cpp
    qwen_ops.cpp
    vae_ops.cpp
    tokenizer.cpp
    scheduler.cpp
    models.cpp
    lora.cpp
    vision.cpp
    text_encoder.cpp
    vae.cpp
    transformer.cpp
    pipeline.cpp
    edit_pipeline.cpp
    controlnet.cpp
    edit_input.cpp
    birefnet.cpp
    birefnet_vulkan_ops.cpp
    face_engine.cpp
)

add_library(qwenimage_core STATIC ${QWENIMAGE_CORE_SOURCES})
add_executable(qwenimage-ncnn-vulkan main.cpp)
add_library(qwenimage_c SHARED c_api.cpp)

include(${CMAKE_CURRENT_SOURCE_DIR}/deps_ncnn.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/deps_codec.cmake)

set(QWENIMAGE_LINK_LIBRARIES ncnn ${DEPS_CODEC_LIBRARIES})

target_include_directories(qwenimage_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/ncnn/src
    ${CMAKE_BINARY_DIR}/deps-install/include
)
target_link_directories(qwenimage_core PUBLIC ${CMAKE_BINARY_DIR}/deps-install/lib)
target_link_libraries(qwenimage_core PUBLIC ${QWENIMAGE_LINK_LIBRARIES})
if(APPLE)
    target_link_libraries(qwenimage_core PUBLIC "-framework Accelerate")
endif()
if(TARGET deps-libpng)
    add_dependencies(qwenimage_core deps-libpng deps-libjpeg-turbo deps-libwebp deps-zlib-ng)
endif()

if(MSVC)
    target_sources(qwenimage-ncnn-vulkan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/app.manifest)
    set_property(TARGET qwenimage-ncnn-vulkan APPEND PROPERTY LINK_OPTIONS "/MANIFEST:EMBED")
endif()
target_link_libraries(qwenimage-ncnn-vulkan PRIVATE qwenimage_core)

target_compile_definitions(qwenimage_c PRIVATE QWENIMAGE_C_API_EXPORTS)
target_link_libraries(qwenimage_c PRIVATE qwenimage_core)

include(GNUInstallDirs)
install(TARGETS qwenimage-ncnn-vulkan qwenimage_c
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_BINDIR}
)

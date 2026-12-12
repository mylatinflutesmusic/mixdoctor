cmake_minimum_required(VERSION 3.25)

# Keep the SDK build to what this plug-in needs.
set(SMTG_ENABLE_VSTGUI_SUPPORT ON)
set(SMTG_ENABLE_VST3_PLUGIN_EXAMPLES OFF)
set(SMTG_ENABLE_VST3_HOSTING_EXAMPLES ON) # provides the validator
set(SMTG_RUN_VST_VALIDATOR ON)
set(SMTG_CREATE_PLUGIN_LINK OFF)
if(WIN32)
    set(SMTG_CREATE_BUNDLE_FOR_WINDOWS ON)
endif()

# macOS 10.13 High Sierra: Intel only, and an old enough target that the
# binary loads on High Sierra.  Set before project() so the SDK inherits it.
if(APPLE AND NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "10.13" CACHE STRING "Minimum macOS version")
endif()
if(APPLE AND NOT DEFINED CMAKE_OSX_ARCHITECTURES)
    set(CMAKE_OSX_ARCHITECTURES "x86_64" CACHE STRING "Target architecture")
endif()

project(AndeanMixDoctor VERSION 1.0.0 LANGUAGES C CXX)

# The VST3 SDK and VSTGUI contain Objective-C++ (.mm) files on macOS.
if(APPLE)
    enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory(third_party/vst3sdk)

set(mixdoctor_sources
    source/factory_mixdoctor.cpp
    source/mixdoctor.cpp
    source/mixdoctor.h
    source/mixdoctor_editor.cpp
    source/mixdoctor_editor.h
    source/mix_report.cpp
    source/mix_report.h
    source/mix_session.cpp
    source/mix_session.h
    source/mix_engine.cpp
    source/mix_engine.h
    source/mix_paths.h
    source/version_mixdoctor.h
    source/wavio.cpp
    source/wavio.h
    # Not part of the prebuilt 'sdk' target, but SingleComponentEffect lives here.
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/vst3sdk/public.sdk/source/vst/vstsinglecomponenteffect.cpp
)

# The bundle entry point differs per platform.
if(WIN32)
    list(APPEND mixdoctor_sources
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/vst3sdk/public.sdk/source/main/dllmain.cpp)
elseif(APPLE)
    list(APPEND mixdoctor_sources
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/vst3sdk/public.sdk/source/main/macmain.cpp)
endif()

smtg_add_vst3plugin(AndeanMixDoctor
    PACKAGE_NAME "Andean Mix Doctor"
    SOURCES_LIST ${mixdoctor_sources})

target_link_libraries(AndeanMixDoctor PRIVATE vstgui_support sdk)

if(WIN32)
    target_compile_definitions(AndeanMixDoctor PRIVATE NOMINMAX UNICODE _UNICODE)
endif()

if(NOT MSVC)
    target_compile_options(AndeanMixDoctor PRIVATE -Wall)
endif()

# Ship the Python engine inside the plug-in bundle (Contents/Resources/engine).
if(APPLE)
    # X.vst3/Contents/Resources/engine
    set(mixdoctor_engine_dir "$<TARGET_BUNDLE_CONTENT_DIR:AndeanMixDoctor>/Resources/engine")
else()
    # X.vst3/Contents/<arch>/../Resources/engine
    set(mixdoctor_engine_dir "$<TARGET_FILE_DIR:AndeanMixDoctor>/../Resources/engine")
endif()

add_custom_command(TARGET AndeanMixDoctor POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/engine"
            "${mixdoctor_engine_dir}"
    COMMENT "[mixdoctor] copying analysis engine into the plug-in bundle")

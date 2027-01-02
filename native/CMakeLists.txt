cmake_minimum_required(VERSION 3.16)
project(vocal_cues VERSION 0.2.2 LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(VOCAL_CUES_BUILD_SHARED "Build libvocal_cues shared library" ON)
option(VOCAL_CUES_BUILD_STATIC "Build libvocal_cues static library" ON)
option(VOCAL_CUES_BUILD_CLI "Build standalone vocal-cues CLI" ON)
option(VOCAL_CUES_BUILD_TESTS "Build C API tests" ON)
option(VOCAL_CUES_ENABLE_AVX2 "Enable AVX2/FMA/F16C SIMD on x86_64 (Haswell 2013+)" ON)
set(VOCAL_CUES_EMBED_VCBIN "" CACHE FILEPATH "Optional .vcbin weight file to embed into standalone vocal-cues CLI")

include(GNUInstallDirs)

set(VC_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/vocal_cues.c
    ${CMAKE_CURRENT_SOURCE_DIR}/vocal_cues_api.c
)

function(vc_apply_flags tgt)
    if(MSVC)
        target_compile_options(${tgt} PRIVATE /O2 /W4 /D_CRT_SECURE_NO_WARNINGS)
        if(VOCAL_CUES_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|x64")
            target_compile_options(${tgt} PRIVATE /arch:AVX2)
        endif()
    else()
        target_compile_options(${tgt} PRIVATE -O3 -Wall -Wextra)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
            if(APPLE)
                target_compile_options(${tgt} PRIVATE -march=armv8.2-a+dotprod+fp16)
            endif()
        elseif(VOCAL_CUES_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            target_compile_options(${tgt} PRIVATE -mavx2 -mfma -mf16c)
        endif()
    endif()
    target_include_directories(${tgt} PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    if(UNIX AND NOT APPLE)
        target_link_libraries(${tgt} PUBLIC m)
    endif()
endfunction()

if(VOCAL_CUES_BUILD_STATIC)
    add_library(vocal_cues_static STATIC ${VC_SOURCES})
    if(MSVC)
        set_target_properties(vocal_cues_static PROPERTIES OUTPUT_NAME vocal_cues_static)
        target_compile_definitions(vocal_cues_static PUBLIC VC_STATIC)
    else()
        set_target_properties(vocal_cues_static PROPERTIES OUTPUT_NAME vocal_cues)
    endif()
    vc_apply_flags(vocal_cues_static)
endif()

if(VOCAL_CUES_BUILD_SHARED)
    add_library(vocal_cues SHARED ${VC_SOURCES})
    target_compile_definitions(vocal_cues PRIVATE VC_BUILDING_DLL)
    vc_apply_flags(vocal_cues)
endif()

if(VOCAL_CUES_BUILD_CLI)
    add_executable(vocal-cues ${CMAKE_CURRENT_SOURCE_DIR}/vocal_cues_cli.c)
    if(TARGET vocal_cues_static)
        target_link_libraries(vocal-cues PRIVATE vocal_cues_static)
    else()
        target_link_libraries(vocal-cues PRIVATE vocal_cues)
    endif()
    vc_apply_flags(vocal-cues)
    if(NOT "${VOCAL_CUES_EMBED_VCBIN}" STREQUAL "")
        if(NOT EXISTS "${VOCAL_CUES_EMBED_VCBIN}")
            message(FATAL_ERROR "VOCAL_CUES_EMBED_VCBIN not found: ${VOCAL_CUES_EMBED_VCBIN}")
        endif()
        set(EMBED_HDR "${CMAKE_CURRENT_BINARY_DIR}/vc_embedded_weights.h")
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        add_custom_command(
            OUTPUT "${EMBED_HDR}"
            COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/embed_vcbin.py" "${VOCAL_CUES_EMBED_VCBIN}" "${EMBED_HDR}"
            DEPENDS "${VOCAL_CUES_EMBED_VCBIN}" "${CMAKE_CURRENT_SOURCE_DIR}/embed_vcbin.py"
            COMMENT "Embedding ${VOCAL_CUES_EMBED_VCBIN} into standalone vocal-cues CLI"
            VERBATIM
        )
        target_sources(vocal-cues PRIVATE "${EMBED_HDR}")
        target_include_directories(vocal-cues PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
        target_compile_definitions(vocal-cues PRIVATE VC_EMBED_WEIGHTS_HEADER="vc_embedded_weights.h")
    endif()
endif()

if(VOCAL_CUES_BUILD_TESTS)
    add_executable(test_c_api ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_c_api.c)
    if(TARGET vocal_cues_static)
        target_link_libraries(test_c_api PRIVATE vocal_cues_static)
    else()
        target_link_libraries(test_c_api PRIVATE vocal_cues)
    endif()
    if(WIN32)
        target_link_libraries(test_c_api PRIVATE psapi)
    endif()
    vc_apply_flags(test_c_api)
endif()

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/vocal-cues.pc.in
    ${CMAKE_CURRENT_BINARY_DIR}/vocal-cues.pc
    @ONLY
)

install(FILES vocal_cues.h vocal_cues_api.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/vocal-cues.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
if(TARGET vocal_cues)
    install(TARGETS vocal_cues
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()
if(TARGET vocal_cues_static)
    install(TARGETS vocal_cues_static ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()
if(TARGET vocal-cues)
    install(TARGETS vocal-cues RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

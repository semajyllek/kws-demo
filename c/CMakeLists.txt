# kws: listen to the microphone for keywords. Needs onnxruntime's C release and miniaudio (scripts/fetch_deps.sh):
#   cmake -S c -B build -DORT_DIR=third_party/onnxruntime-<platform>-1.31.1 && cmake --build build --config Release
cmake_minimum_required(VERSION 3.16)
project(kws C)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(ORT_DIR "" CACHE PATH "onnxruntime C release: has include/ and lib/")
if(NOT EXISTS "${ORT_DIR}/include/onnxruntime_c_api.h")
  message(FATAL_ERROR "ORT_DIR=${ORT_DIR} has no include/onnxruntime_c_api.h (run scripts/fetch_deps.sh)")
endif()
find_library(ORT_LIB NAMES onnxruntime PATHS "${ORT_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
set(MINIAUDIO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/miniaudio" CACHE PATH "folder holding miniaudio.h")
if(NOT EXISTS "${MINIAUDIO_DIR}/miniaudio.h")
  message(FATAL_ERROR "no ${MINIAUDIO_DIR}/miniaudio.h (run scripts/fetch_deps.sh)")
endif()

if(MSVC)
  add_compile_options(/W3 /O2)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
else()
  # No fused multiply-adds the source doesn't write: onnxruntime rounds products and sums separately, and the
  # streaming encoder's results should match it.
  add_compile_options(-O3 -ffp-contract=off -Wall -Wextra -Wno-unused-parameter)
endif()

# the detector as a library (kwspot.h), to link into your own program
add_library(kwspot STATIC kwspot.c sha256.c dwconv.c dwconv_op.c)
target_include_directories(kwspot PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" "${ORT_DIR}/include")
target_link_libraries(kwspot PUBLIC "${ORT_LIB}")
if(NOT WIN32)
  target_link_libraries(kwspot PUBLIC m)
endif()

add_executable(kws kws_main.c mic.c run.c wav.c miniaudio_impl.c)
target_include_directories(kws PRIVATE "${MINIAUDIO_DIR}")
target_link_libraries(kws PRIVATE kwspot)
if(APPLE)
  target_link_libraries(kws PRIVATE "-framework CoreFoundation" "-framework CoreAudio" "-framework AudioToolbox")
  set_target_properties(kws PROPERTIES BUILD_RPATH "@executable_path;${ORT_DIR}/lib")
elseif(UNIX)
  find_package(Threads REQUIRED)
  target_link_libraries(kws PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  set_target_properties(kws PROPERTIES BUILD_RPATH "$ORIGIN;${ORT_DIR}/lib")
endif()
if(WIN32)  # the onnxruntime DLL must sit beside the .exe
  file(GLOB ORT_DLLS "${ORT_DIR}/lib/*.dll")
  add_custom_command(TARGET kws POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ORT_DLLS} $<TARGET_FILE_DIR:kws>)
endif()

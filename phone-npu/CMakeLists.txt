cmake_minimum_required(VERSION 3.18)
project(cat_npu CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(CAT_NPU_WITH_QNN "Build the QNN HTP engine (needs QNN headers)" OFF)
set(QNN_INCLUDE_DIR "" CACHE PATH "QAIRT include/QNN directory")
set(CAT_NPU_VERSION "dev" CACHE STRING "Version string baked into the binary")

include(FetchContent)
# cpp-httplib (MIT, header only).  Pinned; HTTPS support is not needed.
FetchContent_Declare(
  httplib
  URL https://github.com/yhirose/cpp-httplib/archive/refs/tags/v0.18.3.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_GetProperties(httplib)
if(NOT httplib_POPULATED)
  FetchContent_Populate(httplib)
endif()

find_package(Threads REQUIRED)

add_library(catnpu_core STATIC src/postprocess.cpp src/log.cpp src/fake_engine.cpp)
target_include_directories(catnpu_core PUBLIC src)
target_link_libraries(catnpu_core PUBLIC Threads::Threads)

set(SERVER_SRCS src/main.cpp src/sysinfo.cpp)
if(CAT_NPU_WITH_QNN)
  if(NOT EXISTS "${QNN_INCLUDE_DIR}/QnnInterface.h")
    message(FATAL_ERROR "QNN_INCLUDE_DIR must point at QAIRT include/QNN (got '${QNN_INCLUDE_DIR}')")
  endif()
  list(APPEND SERVER_SRCS src/qnn_engine.cpp)
endif()

add_executable(cat-npu-server ${SERVER_SRCS})
target_include_directories(cat-npu-server PRIVATE ${httplib_SOURCE_DIR})
target_compile_definitions(cat-npu-server PRIVATE CAT_NPU_VERSION="${CAT_NPU_VERSION}")
target_link_libraries(cat-npu-server PRIVATE catnpu_core ${CMAKE_DL_LIBS})
if(CAT_NPU_WITH_QNN)
  target_compile_definitions(cat-npu-server PRIVATE CAT_NPU_WITH_QNN=1)
  target_include_directories(cat-npu-server PRIVATE ${QNN_INCLUDE_DIR})
endif()
# Android builds use -DANDROID_STL=c++_static (see scripts/build_android.sh),
# so the binary is self-contained: no libc++_shared.so to push.

if(NOT ANDROID)
  enable_testing()
  add_executable(test_postprocess tests/test_postprocess.cpp)
  target_link_libraries(test_postprocess PRIVATE catnpu_core)
  add_test(NAME postprocess COMMAND test_postprocess)
endif()

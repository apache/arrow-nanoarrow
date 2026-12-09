# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

message(STATUS "Building using CMake version: ${CMAKE_VERSION}")
cmake_minimum_required(VERSION 3.12)

project(NanoArrowExampleCMakeMinimal LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 11)

option(FIND_NANOARROW "Find an existing nanoarrow" ON)
option(TEST_IPC_ONLY "Test IPC without the device or testing extensions" OFF)
option(TEST_USE_PKG_CONFIG "Find a Meson installation through pkg-config" OFF)
set(TEST_CODECS
    0
    CACHE STRING "Expected codec support: 1=Zstandard, 2=LZ4, 3=both")

if(MISSING_CODEC)
  find_package(nanoarrow CONFIG QUIET)
  if(nanoarrow_FOUND)
    message(FATAL_ERROR "nanoarrow must report its missing codec dependency")
  endif()
  return()
endif()

# Exercise packages alongside an unrelated caller-owned flatcc target.
if(DEFINED CALLER_FLATCC_FIRST AND CALLER_FLATCC_FIRST)
  add_library(flatccrt STATIC IMPORTED)
endif()

# When adding nanoarrow's CMake directory to a CMake project that contains a library
# intended for use by others, set NANOARROW_NAMESPACE to rename symbols in the
# nanoarrow library such that they do not collide with other libraries that may also
# link to their own copy of nanoarrow. You may wish to include the namespace only
# on release builds, since the namespace implementation obscures inline help
# available in many text editors.
set(NANOARROW_NAMESPACE "ExampleCmakeScenarios")

include(FetchContent)

if(FIND_NANOARROW)
  # Users should pin to a specific version of nanoarrow if they choose
  # to find nanoarrow rather than pinning to a specific version via
  # FetchContent.
  if(TEST_USE_PKG_CONFIG)
    if(NOT TEST_IPC_ONLY)
      message(FATAL_ERROR "pkg-config consumption requires TEST_IPC_ONLY")
    endif()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(IPC
                      REQUIRED
                      IMPORTED_TARGET
                      nanoarrow
                      nanoarrow-ipc)
  else()
    find_package(nanoarrow REQUIRED)
    if(TEST_IPC_ONLY)
      find_package(nanoarrow REQUIRED)
    endif()
    if(EXPECT_ZSTD_MODULE AND NOT NANOARROW_TEST_ZSTD_MODULE)
      message(FATAL_ERROR "The Zstandard find module was not used")
    endif()
    if(EXPECT_LZ4_MODULE AND NOT NANOARROW_TEST_LZ4_MODULE)
      message(FATAL_ERROR "The LZ4 find module was not used")
    endif()
    if(EXPECT_LZ4_CONFIG AND NOT NANOARROW_TEST_LZ4_CONFIG)
      message(FATAL_ERROR "The LZ4 config package was not used")
    endif()
  endif()
else()
  # We need all these components for our test
  set(NANOARROW_IPC ON)
  if(NOT TEST_IPC_ONLY)
    set(NANOARROW_DEVICE ON)
    set(NANOARROW_TESTING ON)
  endif()

  # Using SOURCE_DIR here such that CI accurately reflects the state of the
  # source; however, using GIT_TAG or URL of a pinned version is a more realistic
  # user pattern.
  fetchcontent_declare(nanoarrow SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")
  fetchcontent_makeavailable(nanoarrow)
endif()

if(DEFINED CALLER_FLATCC_FIRST AND NOT CALLER_FLATCC_FIRST)
  add_library(flatccrt STATIC IMPORTED)
endif()

if(TEST_IPC_ONLY)
  add_executable(ipc_app src/ipc.cpp)
  target_compile_definitions(ipc_app PRIVATE TEST_CODECS=${TEST_CODECS})
  if(TEST_USE_PKG_CONFIG)
    target_link_libraries(ipc_app PRIVATE PkgConfig::IPC)
  elseif(TEST_BUILD_TYPE STREQUAL "static")
    target_link_libraries(ipc_app PRIVATE nanoarrow::nanoarrow_ipc_static)
  elseif(TEST_BUILD_TYPE STREQUAL "shared")
    target_link_libraries(ipc_app PRIVATE nanoarrow::nanoarrow_ipc_shared)
  else()
    target_link_libraries(ipc_app PRIVATE nanoarrow::nanoarrow_ipc)
  endif()
  enable_testing()
  add_test(NAME ipc-roundtrip COMMAND ipc_app)
  return()
endif()

add_executable(minimal_cpp_app src/app.cpp)

if(TEST_BUILD_TYPE STREQUAL "static")
  target_link_libraries(minimal_cpp_app
                        nanoarrow::nanoarrow_static
                        nanoarrow::nanoarrow_device_static
                        nanoarrow::nanoarrow_ipc_static
                        nanoarrow::nanoarrow_testing_static)
elseif(TEST_BUILD_TYPE STREQUAL "shared")
  target_link_libraries(minimal_cpp_app
                        nanoarrow::nanoarrow_shared
                        nanoarrow::nanoarrow_device_shared
                        nanoarrow::nanoarrow_ipc_shared
                        nanoarrow::nanoarrow_testing_shared)
else()
  target_link_libraries(minimal_cpp_app
                        nanoarrow::nanoarrow
                        nanoarrow::nanoarrow_device
                        nanoarrow::nanoarrow_ipc
                        nanoarrow::nanoarrow_testing)
endif()

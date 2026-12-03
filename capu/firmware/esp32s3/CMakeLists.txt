cmake_minimum_required(VERSION 3.16)

# Validate the intended target before generating a target-specific sdkconfig.
set(IDF_TARGET "esp32s3" CACHE STRING "CAPU prototype target")
if(NOT IDF_TARGET STREQUAL "esp32s3")
    message(FATAL_ERROR "This CAPU wrapper requires ESP32-S3.")
endif()
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(capu_guard)
include($ENV{IDF_PATH}/tools/cmake/version.cmake)
if(NOT "${IDF_VERSION_MAJOR}.${IDF_VERSION_MINOR}.${IDF_VERSION_PATCH}" STREQUAL "5.4.2")
    message(FATAL_ERROR "Use the pinned ESP-IDF v5.4.2 toolchain for this prototype.")
endif()

cmake_minimum_required(VERSION 3.16)
project(swiglu_downproj_pdl)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE "Release" CACHE STRING "" FORCE)
set(RUN_MODE "npu" CACHE STRING "")
set(SOC_VERSION "Ascend910B4" CACHE STRING "")

set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann-9.2.1")
endif()
set(ASCEND_HOME_PATH ${ASCEND_CANN_PACKAGE_PATH})

include(${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

ascendc_library(swiglu_downproj_kernels SHARED
    aiv_swiglu.cpp
    aic_downproj.cpp
    mix_swiglu_downproj.cpp
)

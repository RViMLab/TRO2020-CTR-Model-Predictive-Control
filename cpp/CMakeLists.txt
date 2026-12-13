cmake_minimum_required(VERSION 3.16)
project(ctr_mpc CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(ctr src/model.cpp src/nmpc.cpp)
target_include_directories(ctr PUBLIC include)

add_executable(ctr_simulate src/simulate.cpp)
target_link_libraries(ctr_simulate PRIVATE ctr)

add_executable(ctr_tests tests/test_model.cpp)
target_link_libraries(ctr_tests PRIVATE ctr)

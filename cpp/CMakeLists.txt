cmake_minimum_required(VERSION 3.20)

project(drone3d_native VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

add_executable(drone3d_native src/main.cpp)
target_include_directories(drone3d_native PRIVATE include)

add_executable(drone3d_smoke_test tests/smoke_test.cpp)
target_include_directories(drone3d_smoke_test PRIVATE include)

add_test(NAME drone3d.smoke_test COMMAND drone3d_smoke_test)

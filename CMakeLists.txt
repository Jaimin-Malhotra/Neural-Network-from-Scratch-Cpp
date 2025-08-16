cmake_minimum_required(VERSION 3.12)
project(nn_emnist CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(nn_emnist
    src/main.cpp
)

if (MSVC)
    target_compile_options(nn_emnist PRIVATE /W4 /permissive-)
else()
    target_compile_options(nn_emnist PRIVATE -Wall -Wextra -Wpedantic -O3)
endif()

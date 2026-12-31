cmake_minimum_required(VERSION 3.18)
project(usvk_fsr4 LANGUAGES C CXX)

find_package(Vulkan REQUIRED)

add_library(usvk_fsr4 STATIC
    src/usvk_fsr4.c
    src/usvk_fsr4_assets.c
    src/usvk_fsr4_provider.c
    src/usvk_fsr4_schedule.c
    src/usvk_fsr4_stubs.c
    src/usvk_types.c
    src/usvk_vk_min.cpp
    src/usvk_vk_loader.c
)

set_target_properties(usvk_fsr4 PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(usvk_fsr4
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(usvk_fsr4 PUBLIC Vulkan::Vulkan)

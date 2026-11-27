cmake_minimum_required(VERSION 3.22.1)
project(stc15_llama_jni LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)

# 指向 llama.cpp 源码目录（GitHub Actions 或本地通过 -DLLAMA_CPP_DIR 传入，默认在 third_party/llama.cpp）
if(NOT DEFINED LLAMA_CPP_DIR)
    set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/llama.cpp")
endif()

if(EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    add_subdirectory(${LLAMA_CPP_DIR} llama_build)

    add_library(stc15_llama SHARED llama_jni.cpp)
    target_compile_definitions(stc15_llama PRIVATE HAS_LLAMA_CPP=1)
    target_link_libraries(stc15_llama PRIVATE llama log android)
else()
    # 无 llama.cpp 源码时的桩编译模式（仍可正常编译 APK 并使用远程/导入模式）
    add_library(stc15_llama SHARED llama_jni.cpp)
    target_link_libraries(stc15_llama PRIVATE log android)
endif()

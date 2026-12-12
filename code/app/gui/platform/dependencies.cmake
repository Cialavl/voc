set(GLFW_SOURCE    "C:/Cpp_Libs/src/glfw-3.5.1" CACHE PATH "GLFW 源码目录")
set(MKUI_ROOT      "${CPP_LIBS_ROOT}/mkui" CACHE PATH "mkui 安装包")
list(PREPEND CMAKE_PREFIX_PATH "${CPP_LIBS_ROOT}/glfw" "${CPP_LIBS_ROOT}/assimp")

# ---- GLFW：优先源码构建；源码缺失时使用 C:\Cpp_Libs 的预编译包 ----
if (EXISTS "${GLFW_SOURCE}/CMakeLists.txt")
    block()
        set(GLFW_BUILD_EXAMPLES OFF)
        set(GLFW_BUILD_TESTS OFF)
        set(GLFW_BUILD_DOCS OFF)
        set(GLFW_INSTALL OFF)
        set(BUILD_SHARED_LIBS OFF)
        add_subdirectory("${GLFW_SOURCE}" "${CMAKE_BINARY_DIR}/glfw" EXCLUDE_FROM_ALL)
    endblock()
    if (WIN32)
        get_target_property(_glfw_sources glfw SOURCES)
        list(TRANSFORM _glfw_sources REPLACE "^(.*/)?win32_window\\.c$"
            "${CMAKE_CURRENT_LIST_DIR}/glfw_owned_window.c")
        set_property(TARGET glfw PROPERTY SOURCES "${_glfw_sources}")
        target_include_directories(glfw PRIVATE "${GLFW_SOURCE}/src")
    endif ()
else ()
    find_package(glfw3 CONFIG REQUIRED)
    message(STATUS "GLFW: 使用预编译包 ${CPP_LIBS_ROOT}/glfw")
endif ()

find_package(mkui CONFIG REQUIRED PATHS "${MKUI_ROOT}" NO_DEFAULT_PATH)

# 直接链接含 CXX_MODULES 文件集的导入目标会让 CMake 重新编译 SDK 的接口。
function(voc_use_installed_mkui target)
    get_target_property(modules Mk::mkui IMPORTED_CXX_MODULES_RELEASE)
    if (NOT modules)
        message(FATAL_ERROR "mkui 安装包缺少 Release BMI 导出，请检查 ${mkui_DIR}")
    endif ()
    set(references "")
    set(bmis "")
    foreach (entry IN LISTS modules)
        if (NOT entry MATCHES "^([^=]+)=[^,]+,([^,]+[.]ifc)$")
            message(FATAL_ERROR "mkui 安装包的模块缺少 MSVC BMI: ${entry}")
        endif ()
        set(name "${CMAKE_MATCH_1}")
        set(bmi "${CMAKE_MATCH_2}")
        if (NOT EXISTS "${bmi}")
            message(FATAL_ERROR "mkui 模块 ${name} 的 BMI 不存在: ${bmi}")
        endif ()
        string(APPEND references "/reference \"${name}=${bmi}\"\n")
        list(APPEND bmis "${bmi}")
    endforeach ()

    # MKUI 的 IFC 引用 Release std 的声明。MSVC 的 NDEBUG 和 /Oi 均会改变
    # 这些声明在 IFC 中的索引；只对齐工具链的标准库模块，保留业务代码的 Debug 选项。
    file(READ "${CMAKE_CXX_STDLIB_MODULES_JSON}" std_manifest)
    string(JSON module_count LENGTH "${std_manifest}" modules)
    math(EXPR last_module "${module_count} - 1")
    foreach (index RANGE ${last_module})
        string(JSON std_source GET "${std_manifest}" modules ${index} source-path)
        cmake_path(NORMAL_PATH std_source)
        set_property(SOURCE "${std_source}" DIRECTORY "${CMAKE_SOURCE_DIR}" APPEND
            PROPERTY COMPILE_OPTIONS "$<$<NOT:$<CONFIG:Release,RelWithDebInfo>>:/Oi>")
        set_property(SOURCE "${std_source}" DIRECTORY "${CMAKE_SOURCE_DIR}" APPEND
            PROPERTY COMPILE_DEFINITIONS "$<$<NOT:$<CONFIG:Release,RelWithDebInfo>>:NDEBUG>")
    endforeach ()

    # 所有工作台配置使用同一组 /MT Release 库和 IFC。
    get_target_property(archive Mk::mkui IMPORTED_LOCATION_RELEASE)
    target_link_libraries(${target} PRIVATE "${archive}"
        "$<TARGET_PROPERTY:Mk::mkui,INTERFACE_LINK_LIBRARIES>")
    target_compile_options(${target} PRIVATE "$<TARGET_PROPERTY:Mk::mkui,INTERFACE_COMPILE_OPTIONS>")

    set(response "${CMAKE_CURRENT_BINARY_DIR}/mkui-bmi.rsp")
    file(GENERATE OUTPUT "${response}" CONTENT "${references}")
    # MSVC 的隐式头文件依赖不包含 /reference 指定的 IFC。
    set_property(SOURCE ${ARGN} TARGET_DIRECTORY ${target} APPEND PROPERTY COMPILE_OPTIONS "@${response}")
    set_property(SOURCE ${ARGN} TARGET_DIRECTORY ${target} APPEND PROPERTY OBJECT_DEPENDS "${response};${bmis}")
endfunction()

# Initialize the CRT before project() so compiler checks use the SDK's /MT ABI.
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (CMAKE_GENERATOR STREQUAL "Ninja Multi-Config")
    if (NOT DEFINED ENV{CMAKE_CONFIGURATION_TYPES})
        set(CMAKE_CONFIGURATION_TYPES "Release;RelWithDebInfo" CACHE STRING "Build configurations")
    endif ()
elseif (NOT CMAKE_BUILD_TYPE AND NOT DEFINED ENV{CMAKE_BUILD_TYPE})
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif ()

# All project targets importing a BMI use the same C++ compiler options.
function(voc_configure_msvc target)
    target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/permissive-;/Zc:preprocessor;/EHsc;/bigobj;/W3;/wd4267;/wd4244;/wd4305;/wd4309;/wd4005;/wd4068>")
    target_compile_definitions(${target} PRIVATE NOMINMAX _USE_MATH_DEFINES
        _CRT_SECURE_NO_WARNINGS BOOST_ALL_NO_LIB
        _SILENCE_CXX23_DENORM_DEPRECATION_WARNING _SILENCE_ALL_CXX23_DEPRECATION_WARNINGS)
endfunction()

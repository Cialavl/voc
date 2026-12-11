# All targets importing a module must agree on the compiler options for its BMI.
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/permissive-;/Zc:preprocessor;/EHsc;/bigobj;/W3;/wd4267;/wd4244;/wd4305;/wd4309;/wd4005;/wd4068>")
add_compile_definitions(NOMINMAX _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS BOOST_ALL_NO_LIB
    _SILENCE_CXX23_DENORM_DEPRECATION_WARNING _SILENCE_ALL_CXX23_DEPRECATION_WARNINGS)

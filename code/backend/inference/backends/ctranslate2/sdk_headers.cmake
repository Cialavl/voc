# CT2 4.9.1 defines AttentionLayer's destructor before RotaryEmbeddings is
# complete. Keep the SDK's layout and inline ABI while compiling its C++23 users.
function(voc_ct2_sdk_headers target include_dir)
    set(relative_header ctranslate2/layers/attention_layer.h)
    set(header "${include_dir}/${relative_header}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${header}")
    file(READ "${header}" source)
    if (source MATCHES "virtual ~AttentionLayer\\(\\) \\{\\};")
        string(REPLACE "virtual ~AttentionLayer() {};" "virtual ~AttentionLayer();"
            source "${source}")
        string(APPEND source "\ninline ctranslate2::layers::AttentionLayer::~AttentionLayer() = default;\n")
        set(overlay "${CMAKE_CURRENT_BINARY_DIR}/ct2-headers/${target}")
        file(CONFIGURE OUTPUT "${overlay}/${relative_header}" CONTENT "${source}" @ONLY)
        target_include_directories(${target} BEFORE PRIVATE "${overlay}")
    endif ()
    target_include_directories(${target} PRIVATE "${include_dir}")
endfunction()

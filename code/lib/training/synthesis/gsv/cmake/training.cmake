set(GSV_TRAINING_DIR "${PROJECT_SOURCE_DIR}/lib/training/synthesis/gsv/common")
file(GLOB GSV_TRAINING_SOURCES CONFIGURE_DEPENDS "${GSV_TRAINING_DIR}/train/*.cpp")

function(gsv_add_training suffix with_cuda)
    set(training "gsv_training${suffix}")
    add_library(${training} STATIC ${GSV_TRAINING_SOURCES})
    target_include_directories(${training} PRIVATE
        "${GSV_TRAINING_DIR}"
        "${PROJECT_SOURCE_DIR}/lib/training/conversion/rvc/common/train"
        "${GSV_CHECKPOINT_IO}/src/models"
        "${CPP_LIBS_ROOT}/onnxruntime/include")
    target_compile_options(${training} PRIVATE ${GSV_COMPILE_OPTIONS})
    target_link_libraries(${training}
        PUBLIC gsv_core${suffix}
        PRIVATE gsv_checkpoint_io${suffix} voc_audio
            "${CPP_LIBS_ROOT}/Boost/lib/libboost_json-vc145-mt-s-x64-1_91.lib")
    if (with_cuda)
        target_include_directories(${training} PRIVATE "${CUDA_INCLUDE_DIR}")
    endif ()
endfunction()

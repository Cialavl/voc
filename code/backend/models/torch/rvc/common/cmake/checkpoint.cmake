set(rvc_checkpoint_sources "${CMAKE_CURRENT_LIST_DIR}/../src/io")
voc_library(rvc_checkpoint_io
    "${rvc_checkpoint_sources}/checkpoint.cpp"
    "${rvc_checkpoint_sources}/checkpoint_writer.cpp"
    "${rvc_checkpoint_sources}/detail/pickle_reader.cpp"
    "${rvc_checkpoint_sources}/value.cpp")
target_link_libraries(rvc_checkpoint_io PUBLIC rvc_modules PRIVATE voc_torch)

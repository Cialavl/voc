target_sources(voc PRIVATE entry.cpp
    commands/assets.cpp
    commands/transcription.cpp
    commands/workshop.cpp
    commands/integration_selftest.cpp
    commands/annotation.cpp
    commands/synthesis.cpp
    commands/separation.cpp)
target_sources(voc PRIVATE FILE_SET cli_interfaces TYPE CXX_MODULES FILES entry.ixx)

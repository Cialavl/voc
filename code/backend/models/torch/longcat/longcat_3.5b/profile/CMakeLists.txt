add_library(voc_longcat_profile STATIC profile.cpp)
voc_configure_msvc(voc_longcat_profile)
# Pure contract voc.longcat.profile lives in audio/longcat/profile.ixx
# (voc_longcat_profile_api, audio layer). This target only supplies the Torch
# serialization implementation unit; composition roots link it for the symbols.
target_link_libraries(voc_longcat_profile PUBLIC voc_longcat_profile_api PRIVATE voc_foundation voc_torch)

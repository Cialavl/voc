file(COPY "${SOURCE}/" DESTINATION "${DESTINATION}"
    PATTERN "gsv_hubert_audio.dll" EXCLUDE
    PATTERN "gsv_audio_av.dll" EXCLUDE
    PATTERN "rvc_m4a.dll" EXCLUDE
    PATTERN "avcodec-*.dll" EXCLUDE
    PATTERN "avformat-*.dll" EXCLUDE
    PATTERN "avutil-*.dll" EXCLUDE
    PATTERN "swresample-*.dll" EXCLUDE
    PATTERN "sndfile.dll" EXCLUDE)

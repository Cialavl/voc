export module voc.models.vr_separator.vr_presets;
import std;

export extern "C++" {

namespace rvc::models::vr {
// Source: PyMSS VR_MODEL_METADATA and vr_modelparams/*.json.
struct Band {
    int rate, hop, fft, first, stop, hp_start, hp_stop, lp_start, lp_stop;
    std::string_view channel_mode, resampler;
};
struct Parameters {
    std::span<const Band> bands;
    int bins, pre_start, pre_stop;
    bool reverse, mid_side, mid_side_b2;
    float correction_left, correction_right;
};
struct Preset { std::string_view filename, primary, secondary; const Parameters& params; };

inline constexpr Band bands_1band_sr32000_hl512[] = {
    {32000, 512, 2048, 0, 1024, -1, -1, -1, -1, "", "kaiser_fast"},
};
inline constexpr Parameters params_1band_sr32000_hl512 {
    bands_1band_sr32000_hl512, 1024, 1000, 1021, false, false, false, 0.0f, 0.0f};

inline constexpr Band bands_1band_sr33075_hl384[] = {
    {33075, 384, 2048, 0, 1024, -1, -1, -1, -1, "", "sinc_best"},
};
inline constexpr Parameters params_1band_sr33075_hl384 {
    bands_1band_sr33075_hl384, 1024, 1000, 1021, false, false, false, 0.0f, 0.0f};

inline constexpr Band bands_1band_sr44100_hl1024[] = {
    {44100, 1024, 2048, 0, 1024, -1, -1, -1, -1, "", "sinc_best"},
};
inline constexpr Parameters params_1band_sr44100_hl1024 {
    bands_1band_sr44100_hl1024, 1024, 1023, 1024, false, false, false, 0.0f, 0.0f};

inline constexpr Band bands_1band_sr44100_hl512[] = {
    {44100, 512, 2048, 0, 1024, -1, -1, -1, -1, "", "sinc_best"},
};
inline constexpr Parameters params_1band_sr44100_hl512 {
    bands_1band_sr44100_hl512, 1024, 1023, 1024, false, false, false, 0.0f, 0.0f};

inline constexpr Band bands_2band_32000[] = {
    {6000, 66, 512, 0, 240, -1, -1, 60, 118, "", "sinc_fastest"},
    {32000, 352, 1024, 22, 505, 44, 23, -1, -1, "", "sinc_medium"},
};
inline constexpr Parameters params_2band_32000 {
    bands_2band_32000, 768, 710, 731, false, false, false, 0.0f, 0.0f};

inline constexpr Band bands_3band_44100[] = {
    {11025, 128, 768, 0, 278, -1, -1, 28, 140, "", "polyphase"},
    {22050, 256, 768, 14, 322, 70, 14, 283, 314, "", "polyphase"},
    {44100, 512, 768, 131, 313, 154, 141, -1, -1, "", "sinc_medium"},
};
inline constexpr Parameters params_3band_44100 {
    bands_3band_44100, 768, 757, 768, false, false, false, 0.0f, 0.0f};

inline constexpr Band bands_3band_44100_mid[] = {
    {11025, 128, 768, 0, 278, -1, -1, 28, 140, "", "polyphase"},
    {22050, 256, 768, 14, 322, 70, 14, 283, 314, "", "polyphase"},
    {44100, 512, 768, 131, 313, 154, 141, -1, -1, "", "sinc_medium"},
};
inline constexpr Parameters params_3band_44100_mid {
    bands_3band_44100_mid, 768, 757, 768, false, true, false, 0.0f, 0.0f};

inline constexpr Band bands_3band_44100_msb2[] = {
    {11025, 108, 1024, 0, 187, -1, -1, 92, 186, "", "polyphase"},
    {22050, 216, 768, 0, 212, 68, 34, 174, 209, "", "polyphase"},
    {44100, 432, 640, 66, 307, 86, 72, -1, -1, "", "kaiser_fast"},
};
inline constexpr Parameters params_3band_44100_msb2 {
    bands_3band_44100_msb2, 640, 639, 640, false, false, true, 0.0f, 0.0f};

inline constexpr Band bands_4band_44100[] = {
    {11025, 128, 1024, 0, 186, -1, -1, 37, 73, "", "polyphase"},
    {11025, 128, 512, 4, 185, 36, 18, 93, 185, "", "polyphase"},
    {22050, 256, 512, 46, 186, 93, 46, 164, 186, "", "polyphase"},
    {44100, 512, 768, 121, 382, 138, 123, -1, -1, "", "sinc_medium"},
};
inline constexpr Parameters params_4band_44100 {
    bands_4band_44100, 768, 740, 768, false, false, false, 0.0f, 0.0f};

inline constexpr Band bands_4band_v2[] = {
    {7350, 80, 640, 0, 85, -1, -1, 25, 53, "", "polyphase"},
    {7350, 80, 320, 4, 87, 25, 12, 31, 62, "", "polyphase"},
    {14700, 160, 512, 17, 216, 48, 24, 139, 210, "", "polyphase"},
    {44100, 480, 960, 78, 383, 130, 86, -1, -1, "", "kaiser_fast"},
};
inline constexpr Parameters params_4band_v2 {
    bands_4band_v2, 672, 668, 672, false, false, false, 0.0f, 0.0f};

inline constexpr Band bands_4band_v2_sn[] = {
    {7350, 80, 640, 0, 85, -1, -1, 25, 53, "", "polyphase"},
    {7350, 80, 320, 4, 87, 25, 12, 31, 62, "", "polyphase"},
    {14700, 160, 512, 17, 216, 48, 24, 139, 210, "", "polyphase"},
    {44100, 480, 960, 78, 383, 130, 86, -1, -1, "stereo_n", "kaiser_fast"},
};
inline constexpr Parameters params_4band_v2_sn {
    bands_4band_v2_sn, 672, 668, 672, false, false, false, 0.0f, 0.0f};

inline constexpr Band bands_4band_v3[] = {
    {7350, 80, 640, 0, 85, -1, -1, 25, 53, "", "polyphase"},
    {7350, 80, 320, 4, 87, 25, 12, 31, 62, "", "polyphase"},
    {14700, 160, 512, 17, 216, 48, 24, 139, 210, "", "polyphase"},
    {44100, 480, 960, 78, 383, 130, 86, -1, -1, "", "kaiser_fast"},
};
inline constexpr Parameters params_4band_v3 {
    bands_4band_v3, 672, 668, 672, false, false, false, 0.0f, 0.0f};

inline constexpr Band bands_4band_v3_sn[] = {
    {7350, 80, 640, 0, 85, -1, -1, 25, 53, "", "polyphase"},
    {7350, 80, 320, 4, 87, 25, 12, 31, 62, "", "polyphase"},
    {14700, 160, 512, 17, 216, 48, 24, 139, 210, "", "polyphase"},
    {44100, 480, 960, 78, 383, 130, 86, -1, -1, "stereo_n", "kaiser_fast"},
};
inline constexpr Parameters params_4band_v3_sn {
    bands_4band_v3_sn, 672, 668, 672, false, false, false, 0.0f, 0.0f};

inline constexpr Band bands_4band_v4_ms_fullband[] = {
    {7350, 96, 768, 0, 102, -1, -1, 30, 62, "mid_side", "polyphase"},
    {7350, 96, 384, 5, 104, 30, 14, 37, 73, "mid_side", "polyphase"},
    {14700, 192, 640, 20, 259, 58, 29, 191, 262, "mid_side", "polyphase"},
    {44100, 576, 1152, 119, 575, 157, 110, -1, -1, "mid_side", "kaiser_fast"},
};
inline constexpr Parameters params_4band_v4_ms_fullband {
    bands_4band_v4_ms_fullband, 896, -1, -1, false, false, false, 0.0f, 0.0f};

inline constexpr Preset presets[] = {
    {"10_SP-UVR-2B-32000-1.pth", "Instrumental", "Vocals", params_2band_32000},
    {"11_SP-UVR-2B-32000-2.pth", "Instrumental", "Vocals", params_2band_32000},
    {"12_SP-UVR-3B-44100.pth", "Instrumental", "Vocals", params_3band_44100},
    {"13_SP-UVR-4B-44100-1.pth", "Instrumental", "Vocals", params_4band_44100},
    {"14_SP-UVR-4B-44100-2.pth", "Instrumental", "Vocals", params_4band_44100},
    {"15_SP-UVR-MID-44100-1.pth", "Instrumental", "Vocals", params_3band_44100_mid},
    {"16_SP-UVR-MID-44100-2.pth", "Instrumental", "Vocals", params_3band_44100_mid},
    {"17_HP-Wind_Inst-UVR.pth", "No Woodwinds", "Woodwinds", params_4band_v3},
    {"1_HP-UVR.pth", "Instrumental", "Vocals", params_4band_44100},
    {"2_HP-UVR.pth", "Instrumental", "Vocals", params_4band_v2},
    {"3_HP-Vocal-UVR.pth", "Vocals", "Instrumental", params_4band_44100},
    {"4_HP-Vocal-UVR.pth", "Vocals", "Instrumental", params_4band_44100},
    {"5_HP-Karaoke-UVR.pth", "Instrumental", "Vocals", params_4band_v2_sn},
    {"6_HP-Karaoke-UVR.pth", "Instrumental", "Vocals", params_3band_44100_msb2},
    {"7_HP2-UVR.pth", "Instrumental", "Vocals", params_3band_44100_msb2},
    {"8_HP2-UVR.pth", "Instrumental", "Vocals", params_4band_44100},
    {"9_HP2-UVR.pth", "Instrumental", "Vocals", params_4band_44100},
    {"Harmonic_Noise_Separation_yxlllc.pth", "No Aspiration", "Aspiration", params_1band_sr44100_hl1024},
    {"MGM_HIGHEND_v4.pth", "Instrumental", "Vocals", params_1band_sr44100_hl1024},
    {"MGM_LOWEND_A_v4.pth", "Instrumental", "Vocals", params_1band_sr32000_hl512},
    {"MGM_LOWEND_B_v4.pth", "Instrumental", "Vocals", params_1band_sr33075_hl384},
    {"MGM_MAIN_v4.pth", "Instrumental", "Vocals", params_1band_sr44100_hl512},
    {"UVR-BVE-4B_SN-44100-1.pth", "Vocals", "Instrumental", params_4band_v3_sn},
    {"UVR-De-Echo-Aggressive.pth", "No Echo", "Echo", params_4band_v3},
    {"UVR-De-Echo-Normal.pth", "No Echo", "Echo", params_4band_v3},
    {"UVR-DeEcho-DeReverb.pth", "No Reverb", "Reverb", params_4band_v3},
    {"UVR-DeNoise-Lite.pth", "Noise", "No Noise", params_1band_sr44100_hl1024},
    {"UVR-DeNoise.pth", "Noise", "No Noise", params_4band_v3},
    {"UVR-DeReverb-aufr33-jarredou_4band_v4_ms_fullband.pth", "Dry", "Reverb", params_4band_v4_ms_fullband},
};

inline const Preset* find(std::string_view filename) {
    for (const auto& preset : presets) if (preset.filename == filename) return &preset;
    return nullptr;
}
} // namespace rvc::models::vr

}

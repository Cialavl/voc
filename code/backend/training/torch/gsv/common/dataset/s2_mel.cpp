module gsv.training.dataset;
import std;

extern "C++" {
namespace gsv::train {
// ---------------------------------------------------------------------------
// mel 口径表
// ---------------------------------------------------------------------------

const S2MelConfig& s2_mel_config(S2MelProfile profile) {
    static const S2MelConfig kV4{32000, 1280, 320, 1280, 100, 0.0, 0.0};
    static const S2MelConfig kV3{24000, 1024, 256, 1024, 100, 0.0, 0.0};
    return profile == S2MelProfile::v4_32k ? kV4 : kV3;
}

const char* s2_mel_profile_name(S2MelProfile profile) {
    return profile == S2MelProfile::v4_32k ? "v4-32k-1280/320-100mel"
                                           : "v3-24k-1024/256-100mel";
}

std::optional<S2MelProfile> parse_s2_mel_profile(std::string_view text) {
    if (text == "v4") return S2MelProfile::v4_32k;
    if (text == "v3") return S2MelProfile::v3_24k;
    return std::nullopt;
}

std::int64_t s2_mel_bins(S2MelProfile profile) { return s2_mel_config(profile).n_fft / 2 + 1; }

const char* s2_mel_basis_filename(S2MelProfile profile) {
    return profile == S2MelProfile::v4_32k ? "mel_basis_v4_32000_1280_100.bin"
                                           : "mel_basis_v3_24000_1024_100.bin";
}
} // namespace gsv::train
}

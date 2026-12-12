export module rvc.train;
import std;
export import voc.training.mel_preview;

export extern "C++" {

namespace rvc::train {

// The upstream training configuration fixes the number of speaker embeddings.
inline constexpr int kOfficialSpkEmbedDim = 110;

inline bool valid_speaker_name(std::string_view name) {
    return !name.empty() && name.find_first_of("|\r\n") == std::string_view::npos;
}

struct SpeakerInfo {
    std::int64_t id = 0;
    std::string name;
};

struct MultispeakerEntry {
    std::string path;
    std::int64_t speaker_id = 0;
    std::int64_t repeat = 1;
    std::string output_key;
};

struct MultispeakerRow {
    std::string path;
    std::string speaker_name;
    std::int64_t speaker_id = -1;
    std::int64_t repeat = 0;
};

struct MultispeakerManifest {
    std::string root;
    std::vector<SpeakerInfo> speakers;
    std::vector<MultispeakerEntry> entries;
    std::vector<MultispeakerRow> rows;
};

struct MultispeakerRowResult {
    MultispeakerManifest manifest;
    std::vector<std::size_t> invalid_rows; // One-based indexes in the submitted list.
};

std::expected<MultispeakerRowResult, std::string> build_multispeaker_rows(
    const std::vector<MultispeakerRow>& rows, std::stop_token stop = {});
std::expected<MultispeakerManifest, std::string> scan_multispeaker_root(const std::string& root);
std::expected<MultispeakerManifest, std::string> read_multispeaker_manifest(const std::string& path);
std::expected<void, std::string> write_multispeaker_manifest(const std::string& path,
                                                            const MultispeakerManifest& manifest);

} // namespace rvc::train

}

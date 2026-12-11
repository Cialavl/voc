export module voc.assets.whisper_weights;
import std;

export namespace voc::vocsp {

std::string ct2_preset_path(const std::string& preset);
bool prepare_ct2_preset(const std::string& preset, const std::string& folder, std::stop_token stop);

} // namespace voc::vocsp

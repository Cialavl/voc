export module voc.models.fsmn_vad;
import std;
import voc.inference.backends.ggml.execution;

export namespace voc::fsmn_vad {
using Segments = std::vector<std::pair<int, int>>; // Half-open sample ranges at 16 kHz.
Segments detect_speech(const std::filesystem::path &weights, std::span<const float> audio, ggml::Execution stop);
}

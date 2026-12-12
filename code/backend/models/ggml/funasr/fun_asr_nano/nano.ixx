export module voc.models.funasr.fun_asr_nano;
import std;
import voc.models.fsmn_vad;
import voc.inference.backends.ggml.execution;

export namespace voc::funasr {
std::string transcribe_nano(const std::filesystem::path &root, std::span<const float> audio,
                            const fsmn_vad::Segments &segments, ggml::Execution stop);
}

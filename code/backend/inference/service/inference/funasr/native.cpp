module voc.inference.service.funasr.native_api;
import std;
import voc.inference.backends.ggml.cpu_graph;
import voc.models.fsmn_vad;
import voc.models.funasr.fun_asr_nano;
import voc.models.funasr.paraformer;
import voc.models.funasr.common.gguf_files;

extern "C" int voc_funasr_transcribe(const wchar_t *model_dir, int nano, const float *pcm,
                                     std::size_t samples, void *user, FunAsrCancelled cancelled,
                                     FunAsrText report) {
    voc::ggml::Execution stop{{cancelled, user}};
    try {
        if (!model_dir || !report || (samples && !pcm) || samples > std::numeric_limits<int>::max())
            throw std::invalid_argument("无效的 FunASR 输入");
        stop.check();
#ifdef VOC_GPU_HAS_FUNASR
        auto backend = voc::ggml::cuda_backend();
        stop.gpu = backend.get();
#endif
        const std::filesystem::path root(model_dir);
        const std::span audio(pcm, samples);
        const auto segments = voc::fsmn_vad::detect_speech(root / voc::vocsp::funasr_files::kVad, audio, stop);
        stop.check();
        if (segments.empty())
            return 0;
        const auto text = nano ? voc::funasr::transcribe_nano(root, audio, segments, stop)
                               : voc::funasr::transcribe_paraformer(root, audio, segments, stop);
        stop.check();
        report(user, text.data(), text.size());
        return 0;
    } catch (const voc::ggml::Cancelled &) {
        return 1;
    } catch (const std::exception &e) {
        if (stop.requested()) return 1;
        if (report) report(user, e.what(), std::strlen(e.what()));
    } catch (...) {
        constexpr std::string_view message = "FunASR 转写失败";
        if (report) report(user, message.data(), message.size());
    }
    return -1;
}

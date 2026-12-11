export module voc.inference.service.funasr.native_api;
import std;

export extern "C" {
    using FunAsrCancelled = bool (*)(void *);
    using FunAsrText = void (*)(void *, const char *, std::size_t);
    // Returns 0 on success, 1 on cancellation and -1 on failure. The text callback
    // receives UTF-8 and the caller owns its copy.
    int voc_funasr_transcribe(const wchar_t *model_dir, int nano, const float *pcm, std::size_t samples,
                              void *user, FunAsrCancelled cancelled, FunAsrText text);
}

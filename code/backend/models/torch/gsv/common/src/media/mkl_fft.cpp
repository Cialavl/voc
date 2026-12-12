module;
#include <mkl_dfti.h>
#include <mkl_cblas.h>
#include <mkl_vml.h>

// Batched, unscaled, out-of-place real FFT in ATen's MKL frame layout.

module gsv.inference;
import std;

extern "C++" {
extern "C" __declspec(dllexport) int gsv_spectrogram(const float* waveform, float* magnitude,
                                                     long length, long hop, long frames) try {
    std::vector<float> window(length);
    const auto scale = static_cast<float>(2.0 * std::numbers::pi / length);
    for (long i = 0; i < length; ++i) window[i] = i * scale;
    vsCos(length,window.data(),window.data());
    for (auto& value : window) value = .5f - .5f * value;
    std::vector<float> windowed(static_cast<std::size_t>(frames) * length);
    for (long t = 0; t < frames; ++t) {
        const auto* input = waveform + static_cast<std::size_t>(t) * hop;
        auto* output = windowed.data() + static_cast<std::size_t>(t) * length;
        for (long i = 0; i < length; ++i) output[i] = input[i] * window[i];
    }
    const long bins = length / 2 + 1;
    const auto elements = static_cast<std::size_t>(frames) * bins;
    std::vector<float> spectrum(2 * elements);
    DFTI_DESCRIPTOR_HANDLE desc = nullptr;
    auto status = DftiCreateDescriptor(&desc, DFTI_SINGLE, DFTI_REAL, 1, length);
    if (!status) status = DftiSetValue(desc, DFTI_PLACEMENT, DFTI_NOT_INPLACE);
    if (!status) status = DftiSetValue(desc, DFTI_NUMBER_OF_TRANSFORMS, frames);
    if (!status) status = DftiSetValue(desc, DFTI_INPUT_DISTANCE, length);
    if (!status) status = DftiSetValue(desc, DFTI_OUTPUT_DISTANCE, length / 2 + 1);
    if (!status) status = DftiSetValue(desc, DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX);
    if (!status) status = DftiCommitDescriptor(desc);
    if (!status) status = DftiComputeForward(desc, windowed.data(), spectrum.data());
    if (desc) DftiFreeDescriptor(&desc);
    if (status) return static_cast<int>(status);
    for (std::size_t i = 0; i < elements; ++i) {
        const auto re = spectrum[2*i], im = spectrum[2*i+1];
        magnitude[i] = (re*re + im*im) + 1.e-8f;
    }
    for (long t = 0; t < frames; ++t) {
        auto* row = magnitude + static_cast<std::size_t>(t) * bins;
        vsSqrt(bins,row,row);
    }
    return 0;
} catch (const std::bad_alloc&) {
    return DFTI_MEMORY_ERROR;
}

// Basis is mel-major, spectrum is frame-major and output is mel-major.
extern "C" __declspec(dllexport) void gsv_log_mel(const float* basis, const float* spectrum,
                                                  float* output, int mels, int bins, int frames) {
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,mels,frames,bins,1.f,
                basis,bins,spectrum,bins,0.f,output,frames);
    for (int m = 0; m < mels; ++m) {
        auto* row = output + static_cast<std::size_t>(m) * frames;
        for (int t = 0; t < frames; ++t) if (row[t] < 1.e-5f) row[t] = 1.e-5f;
        vsLn(frames,row,row);
    }
}
} // extern "C++"

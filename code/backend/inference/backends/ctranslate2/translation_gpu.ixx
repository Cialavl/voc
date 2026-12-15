export module voc.inference.backends.ctranslate2.translation_gpu;
import std;

export extern "C++" {
extern "C" {

enum VocCt2Operation : std::uint32_t { VOC_CT2_TRANSLATE = 1 };
enum VocCt2Status : std::int32_t { VOC_CT2_OK = 0, VOC_CT2_INVALID_INPUT = 1, VOC_CT2_EXECUTION_FAILED = 2 };

struct VocCt2Text {
    const char* data;
    std::size_t size; // UTF-8 bytes, excludes any terminating NUL.
};

struct VocCt2Sequence {
    const VocCt2Text* tokens;
    std::size_t count;
};

struct VocCt2TranslationOptionsV1 {
    std::uint32_t size;
    std::uint32_t beam_size;
    std::uint32_t hypotheses;
    std::uint32_t max_decoding_length;
};

struct VocCt2Hypothesis {
    VocCt2Sequence text;
    float score;
};

struct VocCt2Translation {
    const VocCt2Hypothesis* hypotheses;
    std::size_t count;
};

struct VocCt2TranslationBatch {
    const VocCt2Translation* translations;
    std::size_t count; // One result per input sequence, in input order.
};

struct VocCt2Translator;

struct VocCt2TranslationApiV1 {
    std::uint32_t size;
    std::uint32_t version;
    // This engine uses CUDA. precision follows CT2's compute_type names.
    // The caller supplies optional UTF-8 error buffers. The DLL writes a NUL-terminated message.
    VocCt2Status (*create)(VocCt2Text folder, std::int32_t device_index, VocCt2Text precision,
                          VocCt2Translator** out, char* error, std::size_t error_size) noexcept;
    // Input views stay valid for the call. The returned batch owns all nested views
    // until release_batch, independently of the translator. Each candidate carries a score.
    VocCt2Status (*translate_batch)(VocCt2Translator*, const VocCt2Sequence* input, std::size_t batch_size,
                                   const VocCt2TranslationOptionsV1*, const VocCt2TranslationBatch** out,
                                   char* error, std::size_t error_size) noexcept;
    void (*release_batch)(const VocCt2TranslationBatch*) noexcept;
    void (*destroy)(VocCt2Translator*) noexcept;
    VocCt2Text (*device)(const VocCt2Translator*, std::int32_t* index) noexcept;
    VocCt2Text (*compute_type)(const VocCt2Translator*) noexcept;
};

// Resolve "voc_ct2_query" by name. Unsupported operation/version pairs return nullptr.
// The table and its function pointers remain valid while the caller holds the DLL.
typedef const void* (*VocCt2Query)(std::uint32_t operation, std::uint32_t version) noexcept;

}
}

module;
#include <torch/types.h>
#include <torch/csrc/jit/api/module.h>

export module gsv.training.sovits.batch;
import std;

export extern "C++" {

namespace gsv::train {

std::size_t enable_s2_checkpointing(torch::jit::Module& model);
void disable_s2_checkpointing(torch::jit::Module& model);

struct S2Sample {
    torch::Tensor ssl, y, mel, text;
    bool validation = false;
    std::int64_t bucket_length = 0;
};

struct S2Batch {
    torch::Tensor ssl, y, mel, text;
    torch::Tensor ssl_lengths, y_lengths, text_lengths, mel_lengths;
};

S2Batch collate_s2_samples(const std::vector<S2Sample>& samples, const std::vector<std::size_t>& indices,
                          const torch::Device& device);

}  // namespace gsv::train

}

export module voc.models.frcrn.speech_frcrn_ans_cirm_16k.denoise;
import std;

export extern "C++" {

namespace gsv::train {

void print_denoise_usage();
int run_denoise_cli(std::span<char*> args);

}  // namespace gsv::train

}

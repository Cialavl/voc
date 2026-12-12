export module voc.training.gsv.gpu_client;
import std;
import voc.training.synthesis.gsv.gpu_abi;

export namespace voc::training {
bool gpu_training_available(const std::string& hint_dir);
int run_gpu_training(const GsvTrainRequest&, GsvTrainLogFn, GsvTrainProgressFn, GsvTrainCancelledFn,
                     void* user, char* error, int error_size);
}

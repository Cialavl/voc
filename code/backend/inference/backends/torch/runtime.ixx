export module voc.inference.backends.torch.runtime;
import std;

export namespace voc::torch_backend {
// The LibTorch interop pool can be configured once per process.
void configure_cpu_runtime(int threads, int interop_threads);
}

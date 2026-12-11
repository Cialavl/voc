export module gsv.torch_environment;
import std;

// ============================================================================
// gsv_cpp —— src/model/torch_env.hpp
//
// libtorch 运行期环境（本工程唯一的「进程级 torch 状态」入口）。
// 本头文件不暴露 torch 类型，方便 core/pipeline 之外的 CLI 层引用。
// ============================================================================

export namespace gsv::model {

// 幂等初始化：确认 CPU-only 可用、打一行后端摘要。任何入口在跑推理前调用一次。
void initialize();

// "2.15.0"
std::string version_string();

// 一行后端摘要：版本 / MKLDNN / CUDA / 线程数 / 默认 dtype
std::string backend_summary();

int cpu_thread_count();
void set_cpu_thread_count(int threads);

// 官方 TTS.py:272-292::set_seed 的 -1 语义：-1 -> 均匀随机 0..2^32-1（每次调用重新抽）。
// 其余值原样返回。推理 CLI / Engine / HTTP 都用它把 seed=-1 变成实际种子后再交给 torch，
// 否则 torch::manual_seed(-1) 会被当成固定的大种子（= 每次结果相同，与官方语义不符）。
std::int64_t resolve_seed(std::int64_t seed);

// torch::manual_seed —— t2s 采样与 cfm 初始噪声都依赖它，必须与 Python 侧同种子同顺序。
// seed=-1 时按官方语义先随机化（见 resolve_seed），并打印实际种子。
void set_seed(std::int64_t seed);

}  // namespace gsv::model

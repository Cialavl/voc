export module tvlib.longcat.dit.dispatch;
import std;

export extern "C++" {

// 由 tools/ModelConversion/gen_aoti_dispatch.py 生成，勿手改。
//
// DiT 的 AOTI 内核有两份（AVX512 / AVX2）。wrapper 里是无前缀的 kernel 调用，
// 由 dit_lt256_dispatch.cpp 按运行 CPU 转发到对应实现。
namespace tvlib::detail {

enum class AotiIsa { Avx512, Avx2 };

// 选择并校验 DiT 内核 ISA：默认优先 AVX512，不支持则回退 AVX2。
// 调试/验证用环境变量 VOC_CPU_ISA=avx512|avx2 可强制指定；强制了但 CPU 不支持会抛异常。
// CPU 二者都不支持时抛 std::runtime_error（不会静默跑错内核）。
AotiIsa aoti_active_isa();

const char* aoti_isa_name(AotiIsa isa);

// 当前实际使用的内核名（"AVX512" / "AVX2"），首次调用会完成检测。
const char* aoti_active_isa_name();

// 调试用：按 kernel 序号是否走 AVX2（默认 = 当前 ISA 选择；VOC_ISA_OVERRIDE 可覆盖）。
bool kernel_uses_avx2(int idx);

} // namespace tvlib::detail

}

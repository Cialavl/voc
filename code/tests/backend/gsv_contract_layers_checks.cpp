// R19(2) 回归：GSV 契约按 @layer 拆分后，模块 gsv 仍是兼容门面，两个子模块可直接导入。
//
// 覆盖点：
//   * 既有调用方写法 `import gsv;` 仍能看到 Request/Events/WeightSources 与插件 C ABI 结构；
//   * 纯值类型（gsv.contracts）与服务接口/适配器 ABI（gsv.service）可被单独导入；
//   * 拆出去的声明没有依赖任何非内联实现（本程序不链接模型运行时，只做类型与默认值断言）。
// 不加载模型、不初始化 Torch、不打开设备、不调用插件导出；可离线运行。
import std;
import gsv;            // 兼容门面：既有调用方入口
import gsv.contracts;  // @layer pure-contract
import gsv.service;    // @layer service-api + @layer adapter-abi

namespace {

// 插件 C ABI 与模型运行时接口只在类型层面出现：decltype 不 ODR-使用符号，不会要求链接 DLL。
static_assert(std::is_function_v<decltype(gsv_gpu_api_version)>);
static_assert(std::is_function_v<decltype(gsv_gpu_run_v5)>);
static_assert(std::is_function_v<decltype(gsv_ctc_api_version)>);
// 插件 C ABI 结构在全局命名空间（与原 gsv/gpu_abi.h 布局一致），不在 gsv:: 下。
static_assert(std::is_trivially_copyable_v<GsvGpuRequest>);
static_assert(std::is_class_v<gsv::Engine>);   // 服务接口：模型运行时实现非内联符号
static_assert(std::is_class_v<gsv::Runner>);
static_assert(std::is_class_v<gsv::Event>);

int failures = 0;

void require(bool condition, std::string_view what) {
    if (!condition) {
        std::println("FAIL {}", what);
        ++failures;
    }
}

}  // namespace

int main() {
    // 门面导入即可构造服务请求；Request 的成员类型来自 gsv.contracts。
    gsv::Request request;
    request.cache_dit.mode = "off";
    request.fp16 = gsv::Fp16Mode::Auto;
    require(request.batch_size == 1, "Request::batch_size 默认值");
    require(request.cache_dit.warmup == 8, "CacheDitOptions::warmup 默认值");

    gsv::Events events;
    events.log = [](gsv::Level, std::string_view) {};
    events.stage = [](gsv::Stage) {};
    require(static_cast<bool>(events.log) && static_cast<bool>(events.stage), "Events 回调可赋值");

    // 直接导入 gsv.contracts：纯值类型无实现依赖。
    gsv::CacheDitOptions cache;
    require(cache.mode == "off" && cache.threshold == 0.02, "gsv.contracts 默认值");
    gsv::SemanticStreamingOptions streaming;
    require(streaming.token_interval == 16, "SemanticStreamingOptions 默认值");

    // 直接导入 gsv.service：服务接口在 gsv::，插件 ABI 结构在全局命名空间。
    gsv::WeightSources weights;
    weights.gpt = "gpt";
    gsv::WeightSources expected;
    expected.gpt = "gpt";
    require(weights == expected, "WeightSources 值语义");

    GsvGpuRequest gpu_request{};
    gpu_request.split_method = "cut5";
    GsvGpuOptions gpu_options;
    require(gpu_options.precision == GsvGpuPrecision::Auto, "插件 ABI 结构经 gsv.service 可见");
    require(std::string_view{gpu_request.split_method} == "cut5", "插件 ABI 结构字段可写");

    if (failures != 0) {
        std::println("{} checks failed", failures);
        return 1;
    }
    std::println("gsv contract layers: ok");
    return 0;
}

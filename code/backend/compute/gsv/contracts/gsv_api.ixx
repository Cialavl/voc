// ============================================================================
// 模块 gsv —— 兼容门面（R19 分层收敛后的入口）
//
// 历史上本文件把纯值类型、推理服务接口和插件 C ABI 混在一个模块里，无法从源码判断某条
// 依赖属于哪一层。现在按层次拆开（同一目标 voc_gsv_contracts，避免大面积改调用方）：
//   * gsv.contracts（gsv_contracts.ixx）    @layer pure-contract  纯参数与枚举；
//   * gsv.service  （gsv_service_api.ixx）  @layer service-api    推理服务接口；
//                                           @layer adapter-abi    插件 C ABI 结构；
//   * gsv（本文件）                         @layer model-runtime  模型运行时辅助声明，并重导出上面两个模块。
// 既有 `import gsv;`/`export import gsv;` 调用方不需要改动；需要严格分层的新代码应直接
// import gsv.contracts 或 gsv.service。由 code/tools/check_architecture.py 的
// ARCH-GSV-LAYER 规则静态校验。
// ============================================================================

export module gsv;
import std;

export import gsv.contracts;
export import gsv.service;

export extern "C++" {

// ---- @layer model-runtime：V5 权重变体识别（由模型运行时实现，服务只读调用） ----
// Returns an empty view if the header does not identify either supported V5 variant.
namespace gsv::model {
std::string_view identify_v5_checkpoint(const std::filesystem::path& path);
}

}

export module gsv.cache;
import std;
import gsv;
import voc.foundation.file_identity;

// ============================================================================
// @layer service-api —— GSV 推理服务会话缓存键（服务适配接口，不是纯值类型契约）
//
// 说明（R19）：本模块导出会话复用身份：ModelKey / ReferenceKey 是纯值类型（可比较、无 SDK），
// 但 model_key()/reference_key() 要查询文件身份（voc.foundation.file_identity 的
// file_identity/model_files），把模型目录、权重与参考音频的大小与写时间纳入缓存键。
// 文件身份查询属于服务适配职责（决定“能否复用已加载模型”），因此本文件标注为 service-api，
// 不再声称 compute/gsv/contracts 下所有内容都是“无实现依赖的纯契约”。
// 纯参数/枚举在 gsv.contracts，推理服务接口在 gsv.service，二者由 gsv 门面重导出。
// 由 code/tools/check_architecture.py 的 ARCH-GSV-LAYER 规则静态校验。
// ============================================================================

export namespace gsv {
struct ModelKey {
    std::string directory, frontend;
    bool cuda;
    int device;
    Fp16Mode precision;
    std::vector<voc::FileIdentity> package, gpt;
    voc::FileIdentity sovits, base;

    bool operator==(const ModelKey&) const = default;
};

inline ModelKey model_key(const Request& request, const WeightSources& weights) {
    return {request.models_dir, request.data_dir, request.use_cuda, request.device_index, request.fp16,
            voc::model_files(request.models_dir), voc::model_files(weights.gpt),
            voc::file_identity(weights.sovits), voc::file_identity(weights.sovits_base)};
}

struct ReferenceKey {
    voc::FileIdentity audio;
    std::string language, text;
    bool operator==(const ReferenceKey&) const = default;
};

inline ReferenceKey reference_key(const Request& request) {
    return {voc::file_identity(request.ref_wav), request.ref_lang, request.ref_text};
}
}

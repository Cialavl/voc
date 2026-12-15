export module rvc.io.probe;
import std;
export import rvc.io.format;

// Media Foundation 编码能力探测的项目接口。
// 合同不暴露第三方张量类型；实现位于 rvc 后端（内部复用 PCM16 编码入口）。

export extern "C++" {

namespace rvc::io {

std::vector<FormatProbeResult> probe_media_foundation_encoders();

}  // namespace rvc::io

}

module rvc.io.probe;
import std;
import rvc.io;
import rvc.io.format;

// Media Foundation 编码能力探测（实现侧）。
// 使用项目宿主 PCM16 编码入口试写 0.05s 静音，不直接依赖 Torch 类型；
// 与旧实现（torch::zeros -> write_audio_file）经过同一条 PCM16 编码路径，
// 临时文件、128 kbps、错误文本与返回明细保持一致。

extern "C++" {

namespace rvc::io {

std::vector<FormatProbeResult> probe_media_foundation_encoders() {
    std::vector<FormatProbeResult> results;
    for (const auto& [format, name] :
         {std::pair{AudioFormat::Flac, "flac"}, std::pair{AudioFormat::Mp3, "mp3"},
          std::pair{AudioFormat::M4a, "m4a"}}) {
        FormatProbeResult result;
        result.format = name;
        std::error_code ec;
        const auto temp = std::filesystem::temp_directory_path(ec) /
                          ("rvc_probe_" + std::string(name) + "." + name);
        if (ec) {
            result.detail = "无法创建临时目录：" + ec.message();
            results.push_back(std::move(result));
            continue;
        }
        std::filesystem::remove(temp, ec);
        const std::vector<std::int16_t> silence(48000 / 20, 0);
        auto written = encode_pcm16_file(temp, std::span<const std::int16_t>(silence), 48000, 1,
                                         format, 128);
        std::error_code size_ec;
        const auto size = std::filesystem::file_size(temp, size_ec);
        if (written && !size_ec && size > 0) {
            result.available = true;
            result.detail = "ok（0.05s 静音试写，文件 " + std::to_string(size) + " 字节）";
        } else {
            result.detail = written ? "试写文件为空" : written.error();
        }
        std::filesystem::remove(temp, ec);
        results.push_back(std::move(result));
    }
    return results;
}

}  // namespace rvc::io

}

module voc.cli;
import std;
import voc.inference.service.rvc;
import voc.inference.separation;

void print_separation_usage() {
    std::println("  voc separate --input <音频或目录> --model <权重或模型组> --out-dir <目录>");
    std::println("               [--config <YAML>] [--device cpu|cuda[:N]|dml[:N]]");
}

int separate_command(std::span<const std::string> args) try {
    voc::SeparationRequest request;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto& key = args[i];
        if (key == "--help" || key == "-h") { print_separation_usage(); return 0; }
        if (++i == args.size() || args[i].starts_with("--")) throw std::invalid_argument("参数缺少值：" + key);
        const auto& value = args[i];
        if (key == "--input") request.input = value;
        else if (key == "--model") request.weights = value;
        else if (key == "--config") request.config = value;
        else if (key == "--out-dir") request.primary = value;
        else if (key == "--device") {
            const auto colon = value.find(':');
            const auto device = value.substr(0, colon);
            if (value == "cpu") request.device = voc::SeparationDevice::Cpu;
            else if (device == "cuda") request.device = voc::SeparationDevice::Cuda;
            else if (device == "dml") request.device = voc::SeparationDevice::DirectMl;
            else throw std::invalid_argument("不支持的分离设备：" + value);
            request.device_index = 0;
            if (colon != value.npos) {
                const auto end = value.data() + value.size();
                const auto [ptr, err] = std::from_chars(value.data() + colon + 1, end, request.device_index);
                if (err != std::errc{} || ptr != end || request.device_index < 0)
                    throw std::invalid_argument("无效的设备编号：" + value);
            }
        } else throw std::invalid_argument("未知分离参数：" + key);
    }
    if (request.input.empty() || request.weights.empty() || request.primary.empty()) {
        print_separation_usage();
        return 1;
    }
    const auto result = voc::inference::separate(request, {}, [](const auto& event) {
        if (!event.message.empty()) std::println("{}", event.message);
    });
    std::println("分离成功 {} / {}，失败 {}", result.completed, result.total, result.failed);
    return result.failed || result.cancelled ? 1 : 0;
} catch (const std::exception& error) {
    std::println("分离失败：{}", error.what());
    return 1;
}

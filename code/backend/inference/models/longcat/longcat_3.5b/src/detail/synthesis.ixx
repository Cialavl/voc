module;

export module tvlib.synthesis;
import std;
import tvlib.detail;

// 内部：用「已加载好模型 + 音色」的后端跑一次完整生成。
// 校验模型/音色路径、加载模型这些事由调用方（Engine / 一次性 synthesize）负责。

export namespace tvlib::detail {

Result run(Backend& backend, const Request& req, const Events& events, std::stop_token stop);

} // namespace tvlib::detail

#include "tools/vocsp/asr_funasr.h"

#include "core/fsutil.h"
#include "core/text.h"
#include "tools/vocsp/asr_download.h"
#include "tools/vocsp/wav_io.h"

#include <windows.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <system_error>

namespace voc::vocsp {
namespace {

namespace fs = std::filesystem;

const wchar_t* executable_name(const std::string& variant) {
    if (variant == "nano") return L"llama-funasr-cli.exe";
    if (variant == "paraformer") return L"llama-funasr-paraformer.exe";
    throw std::invalid_argument("未知 FunASR 模型");
}

fs::path executable_path(const std::string& variant) {
    return to_path(exe_directory()) / L"funasr" / executable_name(variant);
}

constexpr wchar_t kVad[] = L"fsmn-vad.gguf";
constexpr wchar_t kParaformer[] = L"paraformer-q8.gguf";
constexpr wchar_t kEncoder[] = L"funasr-encoder-f16.gguf";
constexpr wchar_t kLlm[] = L"qwen3-0.6b-q4km.gguf";
constexpr AsrAsset kVadAsset{kVad,
    L"https://huggingface.co/FunAudioLLM/fsmn-vad-GGUF/resolve/main/fsmn-vad.gguf",
    1720512, "1270f2559c495f4e7b6e739541151027d360761a3fda43fc147034f5719f5479"};
constexpr AsrAsset kParaformerAsset{kParaformer,
    L"https://huggingface.co/FunAudioLLM/Paraformer-GGUF/resolve/main/paraformer-q8.gguf",
    236929024, "42bf76ea1575a336aaca4c1b7c01a82b79113e6d04d0d6b799561bfcf07ee011"};
constexpr AsrAsset kEncoderAsset{kEncoder,
    L"https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/main/funasr-encoder-f16.gguf",
    469331008, "f92f91d01a24fbed6c863495b2ee8c6a6788144a02858b75743f0946668de8a2"};
constexpr AsrAsset kLlmAsset{kLlm,
    L"https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/main/qwen3-0.6b-q4km.gguf",
    484219776, "cc5057552aa9dddedcda73ea8889854e8a257eb07d0a561b7234465c1e856f22"};

bool prepare_nano_asset(const fs::path& root, AsrAsset asset, std::stop_token stop,bool verify_cached) {
    try {
        return ensure_asr_asset(root, asset, stop, verify_cached);
    } catch (const std::runtime_error&) {
        if (stop.stop_requested()) return false;
        const auto mirror = std::wstring(L"https://modelscope.cn/api/v1/models/FunAudioLLM/Fun-ASR-Nano-GGUF/repo?Revision=master&FilePath=") + asset.filename;
        asset.url = mirror.c_str();
        return ensure_asr_asset(root, asset, stop, verify_cached);
    }
}

using Handle = std::unique_ptr<void, decltype(&CloseHandle)>;

Handle open_stream(const fs::path& path, DWORD access, DWORD create) {
    SECURITY_ATTRIBUTES sharing{sizeof(sharing), nullptr, TRUE};
    HANDLE handle = CreateFileW(path.c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE, &sharing,
                                create, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) throw std::system_error(GetLastError(), std::system_category(), "打开 FunASR 流");
    return Handle(handle, CloseHandle);
}

struct Scratch {
    explicit Scratch(const fs::path& models) {
        static std::atomic<unsigned> count{0};
        do {
            directory = models / (L".voc-asr-" + std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(++count));
        } while (!fs::create_directory(directory));
    }

    ~Scratch() {
        std::error_code ignored;
        for (const auto* name : {L"audio.wav", L"text.txt", L"stderr.txt"}) fs::remove(directory / name, ignored);
        fs::remove(directory, ignored);
    }

    fs::path directory;
};

std::string read_stream(const fs::path& path, std::size_t limit) {
    const auto length = fs::file_size(path);
    if (length > limit) throw std::runtime_error("FunASR 输出异常过长");
    std::string contents(static_cast<std::size_t>(length), '\0');
    std::ifstream input(path, std::ios::binary);
    input.read(contents.data(), static_cast<std::streamsize>(contents.size()));
    if (!input) throw std::runtime_error("无法读取 FunASR 输出");
    return trim_copy(contents);
}

} // namespace

bool funasr_assets_available(const std::string& models, const std::string& variant) {
    const auto root = to_path(models);
    return fs::is_regular_file(executable_path(variant)) && fs::is_regular_file(root / kVad) &&
        (variant == "nano" ? fs::is_regular_file(root / kEncoder) && fs::is_regular_file(root / kLlm)
                           : fs::is_regular_file(root / kParaformer));
}

bool prepare_funasr_assets(const std::string& models, const std::string& variant, std::stop_token stop,bool verify_cached) {
    if (!fs::is_regular_file(executable_path(variant))) {
        throw std::invalid_argument("缺少原生 FunASR 运行文件，请检查程序目录的 funasr 文件夹");
    }
    if (stop.stop_requested()) return false;
    if (models.empty()) throw std::invalid_argument("需要 FunASR 权重目录");
    const auto root = to_path(models);
    if (!ensure_asr_asset(root, kVadAsset, stop, verify_cached)) return false;
    if (variant == "paraformer") return ensure_asr_asset(root, kParaformerAsset, stop, verify_cached);
    return prepare_nano_asset(root, kEncoderAsset, stop, verify_cached) && prepare_nano_asset(root, kLlmAsset, stop, verify_cached);
}

std::string transcribe_funasr(const std::string& models, const std::string& variant,
                            const std::vector<float>& mono, std::stop_token stop) {
    if (stop.stop_requested()) return {};
    if (!funasr_assets_available(models, variant)) throw std::invalid_argument("缺少原生 FunASR 运行文件或对应 GGUF 权重");
    const auto root = fs::absolute(to_path(models));
    const auto executable = executable_path(variant);
    Scratch scratch(root);
    write_wav(wide_to_utf8((scratch.directory / L"audio.wav").wstring()), mono, 16000);

    // Use relative ASCII asset names. The vendor CLI takes narrow argv, while
    // CreateProcessW can set a working directory with any Unicode name.
    std::wstring command = L"\"" + executable.wstring() + L"\" -m ";
    command += variant == "nano" ? kLlm : kParaformer;
    if (variant == "nano") command += std::wstring(L" --enc ") + kEncoder;
    command += std::wstring(L" --vad ") + kVad + L" -a " + scratch.directory.filename().wstring() + L"\\audio.wav";

    const auto out_path = scratch.directory / L"text.txt";
    const auto err_path = scratch.directory / L"stderr.txt";
    auto input = open_stream(L"NUL", GENERIC_READ, OPEN_EXISTING);
    auto output = open_stream(out_path, GENERIC_WRITE, CREATE_NEW);
    auto errors = open_stream(err_path, GENERIC_WRITE, CREATE_NEW);
    STARTUPINFOEXW start{};
    start.StartupInfo.cb = sizeof(start);
    start.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    start.StartupInfo.hStdInput = input.get();
    start.StartupInfo.hStdOutput = output.get();
    start.StartupInfo.hStdError = errors.get();
    std::array<HANDLE, 3> inherited{input.get(), output.get(), errors.get()};
    SIZE_T bytes = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
    std::vector<std::byte> attributes(bytes);
    start.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes.data());
    if (!InitializeProcThreadAttributeList(start.lpAttributeList, 1, 0, &bytes)) {
        throw std::system_error(GetLastError(), std::system_category(), "创建 FunASR 进程属性");
    }
    const auto release_attributes = [](LPPROC_THREAD_ATTRIBUTE_LIST list) { DeleteProcThreadAttributeList(list); };
    const auto list_guard = std::unique_ptr<std::remove_pointer_t<LPPROC_THREAD_ATTRIBUTE_LIST>, decltype(release_attributes)>(
        start.lpAttributeList, release_attributes);
    if (!UpdateProcThreadAttribute(start.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                   inherited.data(), sizeof(inherited), nullptr, nullptr)) {
        throw std::system_error(GetLastError(), std::system_category(), "设置 FunASR 进程流");
    }
    if (stop.stop_requested()) return {};
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(executable.c_str(), command.data(), nullptr, nullptr, TRUE,
        CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr, root.c_str(), &start.StartupInfo, &process)) {
        throw std::system_error(GetLastError(), std::system_category(), "启动原生 FunASR");
    }
    const auto wait_for = Handle(process.hProcess, CloseHandle);
    CloseHandle(process.hThread);
    input.reset();
    output.reset();
    errors.reset();
    DWORD waited = WAIT_TIMEOUT;
    while ((waited = WaitForSingleObject(wait_for.get(), 40)) == WAIT_TIMEOUT) {
        if (stop.stop_requested()) {
            TerminateProcess(wait_for.get(), 1);
            WaitForSingleObject(wait_for.get(), INFINITE);
            return {};
        }
    }
    DWORD code = 0;
    if (waited != WAIT_OBJECT_0 || !GetExitCodeProcess(wait_for.get(), &code)) {
        throw std::system_error(GetLastError(), std::system_category(), "等待读取 FunASR 结果");
    }
    if (code) {
        auto message = read_stream(err_path, 1 << 20);
        if (message.size() > 1200) message.erase(0, message.size() - 1200);
        throw std::runtime_error("原生 FunASR 退出：" + std::to_string(code) + " · " + message);
    }
    return read_stream(out_path, 1 << 20);
}

} // namespace voc::vocsp

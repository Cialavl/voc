export module rvc.runtime;
import std;

// RVC 推理/管线的项目自有运行时词汇。
//
// 本模块是纯项目合同：不包含、前置声明或导出任何第三方张量/设备库类型，
// 也不依赖其头文件或链接目标。底层只读映射只在私有实现中完成，
// 保持现有 CPU/CUDA 与 fp32/fp16 语义。

export extern "C++" {

namespace rvc {

/// 推理设备编号。沿用原底层设备编号的 8 位有符号取值范围，
/// 进入底层前无需窄化；-1 表示未指定（CUDA 下为当前设备）。
/// 用项目别名而非第三方别名，公开接口不再依赖其头文件。
using DeviceIndex = std::int8_t;

inline constexpr DeviceIndex kUnspecifiedDeviceIndex = static_cast<DeviceIndex>(-1);
inline constexpr DeviceIndex kMaxDeviceIndex = static_cast<DeviceIndex>(127);

enum class DeviceKind : std::uint8_t { Cpu, Cuda };

/// 项目自有的设备值类型。目前只表达 RVC 实际支持的 CPU/CUDA；
/// 不把底层设备对象原样重导出，也不把未知设备静默折叠为 CPU。
struct Device {
    DeviceKind kind = DeviceKind::Cpu;
    DeviceIndex index = kUnspecifiedDeviceIndex;

    static constexpr Device cpu() noexcept { return {DeviceKind::Cpu, kUnspecifiedDeviceIndex}; }
    static constexpr Device cuda(DeviceIndex index = kUnspecifiedDeviceIndex) noexcept {
        return {DeviceKind::Cuda, index};
    }

    [[nodiscard]] constexpr bool is_cpu() const noexcept { return kind == DeviceKind::Cpu; }
    [[nodiscard]] constexpr bool is_cuda() const noexcept { return kind == DeviceKind::Cuda; }
    [[nodiscard]] constexpr bool has_index() const noexcept { return index >= 0; }

    friend constexpr bool operator==(const Device&, const Device&) = default;
};

/// RVC 浮点推理/管线的项目精度。仅覆盖实际接受的两档；
/// 整数、布尔、复数等标量类型只属于底层实现内部。
enum class DataType : std::uint8_t { Float32, Float16 };

}  // namespace rvc

}

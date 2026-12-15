module;
#include <windows.h>
#include <dwmapi.h>
#include <d3d11.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>

module voc.gui.window_capture;
import std;

namespace voc::ui {
namespace {
namespace capture = winrt::Windows::Graphics::Capture;
namespace dx = winrt::Windows::Graphics::DirectX;
using SurfaceAccess = ::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess;

// 捕获帧包含系统标题栏。使用同一组物理像素坐标裁出客户区，绝不读取桌面。
RECT client_area(HWND hwnd) {
    RECT frame{}, client{};
    winrt::check_hresult(DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, &frame, sizeof(frame)));
    winrt::check_bool(GetClientRect(hwnd, &client));
    POINT origin{};
    winrt::check_bool(ClientToScreen(hwnd, &origin));
    OffsetRect(&client, origin.x - frame.left, origin.y - frame.top);
    return client;
}

// 保持原有 24 位 BMP 格式，跳过 GPU 行尾填充和 BGRA 的透明通道。
std::vector<std::byte> read_pixels(ID3D11DeviceContext& context, ID3D11Texture2D& texture, RECT area) {
    const auto width = static_cast<std::size_t>(area.right - area.left);
    const auto height = static_cast<std::size_t>(area.bottom - area.top);
    const auto stride = (width * 3 + 3) & ~std::size_t{3};
    std::vector<std::byte> pixels(stride * height);
    D3D11_MAPPED_SUBRESOURCE view{};
    winrt::check_hresult(context.Map(&texture, 0, D3D11_MAP_READ, 0, &view));
    const auto* first = static_cast<const std::byte*>(view.pData) + area.top * view.RowPitch + area.left * 4;
    bool uniform = true;
    for (std::size_t y = 0; y < height; ++y) {
        const auto* row = first + y * view.RowPitch;
        auto* out = pixels.data() + (height - 1 - y) * stride;
        for (std::size_t x = 0; x < width; ++x) {
            std::memcpy(out + x * 3, row + x * 4, 3);
            if (uniform && std::memcmp(row + x * 4, first, 3) != 0) uniform = false;
        }
    }
    context.Unmap(&texture, 0);
    if (uniform) pixels.clear();
    return pixels;
}

void write_bitmap(const std::filesystem::path& path, const std::vector<std::byte>& pixels, RECT area) {
    BITMAPINFOHEADER header{};
    header.biSize = sizeof(header);
    header.biWidth = area.right - area.left;
    header.biHeight = area.bottom - area.top;
    header.biPlanes = 1;
    header.biBitCount = 24;
    header.biCompression = BI_RGB;
    header.biSizeImage = static_cast<DWORD>(pixels.size());
    BITMAPFILEHEADER file_header{};
    file_header.bfType = 0x4d42;
    file_header.bfOffBits = sizeof(file_header) + sizeof(header);
    file_header.bfSize = file_header.bfOffBits + header.biSizeImage;
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(reinterpret_cast<const char*>(&file_header), sizeof(file_header));
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));
    out.write(reinterpret_cast<const char*>(pixels.data()), pixels.size());
    out.close();
}
} // namespace

struct WindowCapture::State {
    winrt::com_ptr<ID3D11Device> device;
    winrt::com_ptr<ID3D11DeviceContext> context;
    capture::Direct3D11CaptureFramePool pool{nullptr};
    capture::GraphicsCaptureSession session{nullptr};

    explicit State(HWND hwnd) {
        winrt::check_hresult(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT, nullptr, 0, D3D11_SDK_VERSION,
            device.put(), nullptr, context.put()));
        dx::Direct3D11::IDirect3DDevice graphics{nullptr};
        winrt::check_hresult(CreateDirect3D11DeviceFromDXGIDevice(device.as<IDXGIDevice>().get(),
            reinterpret_cast<IInspectable**>(winrt::put_abi(graphics))));
        auto interop = winrt::get_activation_factory<capture::GraphicsCaptureItem, IGraphicsCaptureItemInterop>();
        capture::GraphicsCaptureItem item{nullptr};
        winrt::check_hresult(interop->CreateForWindow(hwnd, winrt::guid_of<capture::GraphicsCaptureItem>(),
            winrt::put_abi(item)));
        pool = capture::Direct3D11CaptureFramePool::CreateFreeThreaded(
            graphics, dx::DirectXPixelFormat::B8G8R8A8UIntNormalized, 2, item.Size());
        session = pool.CreateCaptureSession(item);
        session.IsCursorCaptureEnabled(false);
        session.StartCapture();
    }

    CaptureStatus save(HWND hwnd, const std::filesystem::path& path) {
        auto frame = pool.TryGetNextFrame();
        if (!frame) return CaptureStatus::pending;
        const auto area = client_area(hwnd);
        const auto size = frame.ContentSize();
        if (area.left < 0 || area.top < 0 || area.right > size.Width || area.bottom > size.Height ||
            area.right <= area.left || area.bottom <= area.top) return CaptureStatus::pending;

        winrt::com_ptr<ID3D11Texture2D> source;
        winrt::check_hresult(frame.Surface().as<SurfaceAccess>()->GetInterface(IID_PPV_ARGS(source.put())));
        D3D11_TEXTURE2D_DESC desc{};
        source->GetDesc(&desc);
        if (size.Width > static_cast<int>(desc.Width) || size.Height > static_cast<int>(desc.Height))
            return CaptureStatus::failed;
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = desc.MiscFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        winrt::com_ptr<ID3D11Texture2D> staging;
        winrt::check_hresult(device->CreateTexture2D(&desc, nullptr, staging.put()));
        context->CopyResource(staging.get(), source.get());
        const auto pixels = read_pixels(*context.get(), *staging.get(), area);
        if (pixels.empty()) return CaptureStatus::pending;
        write_bitmap(path, pixels, area);
        return CaptureStatus::saved;
    }
};

WindowCapture::WindowCapture() = default;
WindowCapture::~WindowCapture() = default;

CaptureStatus WindowCapture::save(std::uintptr_t window, const std::filesystem::path& path) try {
    // 每次切页稳定后才建立该页的捕获会话，避免拿到异步队列中上一页的帧。
    const auto hwnd = reinterpret_cast<HWND>(window);
    if (std::getenv("VOC_CAPTURE_DEBUG")) {
        RECT rc{};
        GetWindowRect(hwnd, &rc);
        std::cerr << "[voc] capture target hwnd=" << static_cast<void*>(hwnd)
                  << " isWindow=" << (IsWindow(hwnd) ? 1 : 0)
                  << " visible=" << (IsWindowVisible(hwnd) ? 1 : 0)
                  << " iconic=" << (IsIconic(hwnd) ? 1 : 0)
                  << " style=0x" << std::hex << GetWindowLongPtrW(hwnd, GWL_STYLE)
                  << " exStyle=0x" << GetWindowLongPtrW(hwnd, GWL_EXSTYLE) << std::dec
                  << " rect=" << rc.left << ',' << rc.top << ',' << rc.right << ',' << rc.bottom << '\n';
    }
    if (!state_) state_ = std::make_unique<State>(hwnd);
    const auto status = state_->save(hwnd, path);
    if (status != CaptureStatus::pending) {
        state_->session.Close();
        state_->pool.Close();
        state_.reset();
    }
    return status;
} catch (const winrt::hresult_error& error) {
    // 新建/首次呈现的浮动窗口偶尔会短暂拒绝捕获会话；丢弃本次会话并在后续帧重试，
    // 由调用方的总帧数上限判定真正失败，避免一次瞬时失败终止整轮 GUI 自检。
    if (std::getenv("VOC_CAPTURE_DEBUG")) {
        std::cerr << "[voc] Windows Graphics Capture: " << winrt::to_string(error.message())
                  << " (hwnd=0x" << std::hex << window << ", code=0x"
                  << static_cast<std::uint32_t>(error.code()) << ")\n";
    }
    state_.reset();
    return CaptureStatus::pending;
} catch (const std::exception& error) {
    std::cerr << "[voc] screenshot: " << error.what() << '\n';
    return CaptureStatus::failed;
}

} // namespace voc::ui

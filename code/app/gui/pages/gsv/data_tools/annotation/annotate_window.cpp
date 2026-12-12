module;

#include <windows.h>
#include <commctrl.h>
#include <mmsystem.h>

#include <cmath>
#include <cwchar>

module voc.gui.annotation_window;
import voc.tasks.tasks;
import gsv.training.data;
import std;
import gsv;
import gsv.core;
import gsv.utf8.paths;

namespace voc::ui {
namespace {
using namespace gsv;
using gsv::train::AnnotationWindowModel;

enum ControlId {
    kRows = 101, kText, kBack, kNext, kSave, kPlay, kStop, kSeek, kSplit, kGap, kMerge, kDelete, kInvert
};
constexpr int kTimelineRange = 10000;

std::wstring wide(std::string_view text) {
    return utf8::to_path(text).wstring();
}

std::wstring window_text(HWND handle) {
    std::wstring text(static_cast<std::size_t>(GetWindowTextLengthW(handle)) + 1, L'\0');
    text.resize(static_cast<std::size_t>(GetWindowTextW(handle, text.data(), static_cast<int>(text.size()))));
    return text;
}

class Playback {
public:
    ~Playback() { stop(); }

    void start(const core::DecodedAudio& audio, std::size_t first) {
        stop();
        if (first >= audio.samples.size()) first = 0;
        const auto count = audio.samples.size() - first;
        if (count > (std::numeric_limits<DWORD>::max)() / sizeof(short)) {
            throw std::runtime_error(gsv::i18n::gsv_caption("试听片段过长"));
        }
        pcm_.resize(count);
        for (std::size_t i = 0; i < pcm_.size(); ++i) {
            const auto sample = audio.samples[first + i];
            pcm_[i] = std::isfinite(sample) ? static_cast<short>(std::clamp(sample * 32768.0f, -32768.0f, 32767.0f)) : 0;
        }
        WAVEFORMATEX format{};
        format.wFormatTag = WAVE_FORMAT_PCM;
        format.nChannels = 1;
        format.nSamplesPerSec = audio.sample_rate;
        format.nAvgBytesPerSec = audio.sample_rate * sizeof(short);
        format.nBlockAlign = sizeof(short);
        format.wBitsPerSample = 16;
        if (waveOutOpen(&device_, WAVE_MAPPER, &format, 0, 0, CALLBACK_NULL) != MMSYSERR_NOERROR) {
            throw std::runtime_error(gsv::i18n::gsv_caption("无法打开音频输出设备"));
        }
        header_ = {};
        header_.lpData = reinterpret_cast<LPSTR>(pcm_.data());
        header_.dwBufferLength = static_cast<DWORD>(pcm_.size() * sizeof(short));
        if (waveOutPrepareHeader(device_, &header_, sizeof(header_)) != MMSYSERR_NOERROR ||
            waveOutWrite(device_, &header_, sizeof(header_)) != MMSYSERR_NOERROR) {
            stop();
            throw std::runtime_error(gsv::i18n::gsv_caption("无法开始播放"));
        }
        first_ = first;
    }

    void stop() noexcept {
        if (device_) {
            waveOutReset(device_);
            if (header_.dwFlags & WHDR_PREPARED) waveOutUnprepareHeader(device_, &header_, sizeof(header_));
            waveOutClose(device_);
            device_ = nullptr;
        }
    }

    std::optional<std::size_t> position() {
        if (!device_) return std::nullopt;
        if (header_.dwFlags & WHDR_DONE) {
            const auto end = first_ + pcm_.size();
            stop();
            return end;
        }
        MMTIME where{};
        where.wType = TIME_SAMPLES;
        if (waveOutGetPosition(device_, &where, sizeof(where)) != MMSYSERR_NOERROR) return std::nullopt;
        if (where.wType == TIME_SAMPLES) return first_ + where.u.sample;
        if (where.wType == TIME_BYTES) return first_ + where.u.cb / sizeof(short);
        return std::nullopt;
    }

private:
    HWAVEOUT device_{};
    WAVEHDR header_{};
    std::vector<short> pcm_;
    std::size_t first_ = 0;
};

class AnnotationWindow {
public:
    AnnotationWindow(AnnotationWindowModel model, std::size_t start, std::size_t size)
        : model_(std::move(model)), first_(start), page_size_(size) {}

    void run(std::stop_token stop) {
        if (stop.stop_requested()) return;
        shutdown_ = stop;
        INITCOMMONCONTROLSEX controls{sizeof(controls), ICC_BAR_CLASSES};
        if (!InitCommonControlsEx(&controls)) throw std::runtime_error(gsv::i18n::gsv_caption("初始化标注控件失败"));
        WNDCLASSW window_class{};
        window_class.lpfnWndProc = procedure;
        window_class.hInstance = GetModuleHandleW(nullptr);
        window_class.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        window_class.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_BTNFACE + 1);
        window_class.lpszClassName = L"GsvAnnotationEditor";
        if (!RegisterClassW(&window_class) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
            throw std::runtime_error(gsv::i18n::gsv_caption("注册标注窗口失败"));
        }
        window_ = CreateWindowExW(0, window_class.lpszClassName, wide(gsv::i18n::gsv_caption("GPT-SoVITS 标注")).c_str(),
                                  WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT, CW_USEDEFAULT,
                                  880, 610, nullptr, nullptr, window_class.hInstance, this);
        if (!window_) throw std::runtime_error(creation_failure_.empty() ? gsv::i18n::gsv_caption("创建标注窗口失败") : creation_failure_);
        ShowWindow(window_, SW_SHOW);
        MSG message{};
        while (IsWindow(window_)) {
            const BOOL result = GetMessageW(&message, nullptr, 0, 0);
            if (result <= 0) {
                DestroyWindow(window_);
                if (result < 0) throw std::runtime_error(gsv::i18n::gsv_caption("读取标注窗口消息失败"));
                return;
            }
            if (message.message == WM_KEYDOWN && message.wParam == 'S' && (GetKeyState(VK_CONTROL) & 0x8000)) {
                SendMessageW(window_, WM_COMMAND, kSave, 0);
            } else if (!IsDialogMessageW(window_, &message)) {
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        }
    }

private:
    static LRESULT CALLBACK procedure(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
        if (message == WM_NCCREATE) {
            const auto* creation = reinterpret_cast<const CREATESTRUCTW*>(lparam);
            auto* editor = static_cast<AnnotationWindow*>(creation->lpCreateParams);
            editor->window_ = window;
            SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(editor));
        }
        auto* editor = reinterpret_cast<AnnotationWindow*>(GetWindowLongPtrW(window, GWLP_USERDATA));
        if (editor) {
            try {
                return editor->handle(message, wparam, lparam);
            } catch (const std::exception& error) {
                if (message == WM_CREATE) {
                    editor->creation_failure_ = error.what();
                    return -1;
                }
                MessageBoxW(window, wide(error.what()).c_str(), wide(gsv::i18n::gsv_caption("标注操作失败")).c_str(), MB_OK | MB_ICONERROR);
                return 0;
            }
        }
        return DefWindowProcW(window, message, wparam, lparam);
    }

    HWND control(const wchar_t* type, const wchar_t* caption, DWORD style, int id = 0, DWORD ex_style = 0) const {
        const auto handle = CreateWindowExW(ex_style, type, caption, WS_CHILD | WS_VISIBLE | style, 0, 0, 0, 0,
                                             window_, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                                             GetModuleHandleW(nullptr), nullptr);
        if (!handle) throw std::runtime_error(gsv::i18n::gsv_caption("创建标注控件失败"));
        SendMessageW(handle, WM_SETFONT, reinterpret_cast<WPARAM>(GetStockObject(DEFAULT_GUI_FONT)), TRUE);
        return handle;
    }

    HWND button(const wchar_t* title, int id) const { return control(L"BUTTON", title, WS_TABSTOP, id); }

    void create() {
        back_ = button(wide(gsv::i18n::gsv_caption("上一页")).c_str(), kBack);
        next_ = button(wide(gsv::i18n::gsv_caption("下一页")).c_str(), kNext);
        invert_ = button(wide(gsv::i18n::gsv_caption("反选当前页")).c_str(), kInvert);
        save_ = button(wide(gsv::i18n::gsv_caption("保存")).c_str(), kSave);
        page_ = control(L"STATIC", L"", SS_CENTERIMAGE);
        rows_ = control(L"LISTBOX", L"", WS_TABSTOP | WS_VSCROLL | LBS_NOTIFY | LBS_EXTENDEDSEL | LBS_NOINTEGRALHEIGHT,
                        kRows, WS_EX_CLIENTEDGE);
        path_ = control(L"EDIT", L"", ES_READONLY | ES_AUTOHSCROLL, 0, WS_EX_CLIENTEDGE);
        text_ = control(L"EDIT", L"", WS_TABSTOP | WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_WANTRETURN,
                        kText, WS_EX_CLIENTEDGE);
        play_ = button(wide(gsv::i18n::gsv_caption("播放")).c_str(), kPlay);
        stop_ = button(wide(gsv::i18n::gsv_caption("停止")).c_str(), kStop);
        time_ = control(L"STATIC", L"", SS_CENTERIMAGE);
        seek_ = control(TRACKBAR_CLASSW, L"", WS_TABSTOP | TBS_NOTICKS, kSeek);
        SendMessageW(seek_, TBM_SETRANGEMAX, FALSE, kTimelineRange);
        split_ = button(wide(gsv::i18n::gsv_caption("在当前位置拆分")).c_str(), kSplit);
        gap_label_ = control(L"STATIC", wide(gsv::i18n::gsv_caption("合并间隔（秒）")).c_str(), SS_CENTERIMAGE);
        gap_ = control(L"EDIT", L"0", WS_TABSTOP | ES_AUTOHSCROLL, kGap, WS_EX_CLIENTEDGE);
        merge_ = button(wide(gsv::i18n::gsv_caption("合并选中")).c_str(), kMerge);
        remove_ = button(wide(gsv::i18n::gsv_caption("删除选中")).c_str(), kDelete);
        status_ = control(L"STATIC", L"", SS_CENTERIMAGE);
        if (!SetTimer(window_, 1, 65, nullptr)) throw std::runtime_error(gsv::i18n::gsv_caption("创建播放计时器失败"));
        refresh_rows(first_);
    }

    void layout(int width, int height) const {
        const auto place = [](HWND item, int x, int y, int w, int h) { MoveWindow(item, x, y, w, h, TRUE); };
        const auto preferred = [](HWND item, int minimum) {
            const auto title = window_text(item);
            const auto dc = GetDC(item);
            const auto font = SelectObject(dc, reinterpret_cast<HFONT>(SendMessageW(item, WM_GETFONT, 0, 0)));
            SIZE size{};
            GetTextExtentPoint32W(dc, title.data(), static_cast<int>(title.size()), &size);
            SelectObject(dc, font);
            ReleaseDC(item, dc);
            return std::max(minimum, static_cast<int>(size.cx) + 18);
        };
        const int left_end = std::clamp(width / 3, 225, 330);
        const int right_x = left_end + 20;
        const int right_w = width - right_x - 12;
        const int actions_y = height - 67;
        const int save_width = preferred(save_, 82);
        int x = 12;
        const auto button_at = [&](HWND handle, int y, int minimum) {
            const int w = preferred(handle, minimum);
            place(handle, x, y, w, 28);
            x += w + 6;
        };
        button_at(back_, 12, 70);
        button_at(next_, 12, 70);
        button_at(invert_, 12, 100);
        place(page_, x, 12, width - x - save_width - 24, 28);
        place(save_, width - save_width - 12, 12, save_width, 28);
        place(rows_, 12, 49, left_end, height - 86);
        place(path_, right_x, 49, right_w, 25);
        x = right_x;
        button_at(play_, 82, 58);
        button_at(stop_, 82, 58);
        place(time_, x, 82, width - x - 12, 27);
        place(seek_, right_x, 110, right_w, 28);
        place(text_, right_x, 144, right_w, actions_y - 188);
        x = right_x;
        button_at(split_, actions_y - 34, 114);
        button_at(gap_label_, actions_y - 34, 89);
        place(gap_, x, actions_y - 34, 38, 26);
        x = right_x;
        button_at(merge_, actions_y, 78);
        button_at(remove_, actions_y, 78);
        place(status_, 12, height - 31, width - 24, 23);
    }

    void refresh_rows(std::size_t desired) {
        const auto total = model_.size();
        first_ = total ? std::min(first_, total - 1) / page_size_ * page_size_ : 0;
        const auto count = std::min(page_size_, total - first_);
        SendMessageW(rows_, LB_RESETCONTENT, 0, 0);
        for (std::size_t i = first_; i < first_ + count; ++i) {
            const auto label = std::format(L"{}   {}", i + 1, model_.audio(i).filename().wstring());
            const auto item = SendMessageW(rows_, LB_ADDSTRING, 0, reinterpret_cast<LPARAM>(label.c_str()));
            if (item == LB_ERR || item == LB_ERRSPACE) throw std::runtime_error(gsv::i18n::gsv_caption("无法显示标注条目"));
        }
        SetWindowTextW(page_, std::format(L"{}–{} / {}", count ? first_ + 1 : 0, first_ + count, total).c_str());
        EnableWindow(back_, first_ > 0);
        EnableWindow(next_, first_ + count < total);
        current_.reset();
        if (count) {
            const auto item = std::clamp(desired, first_, first_ + count - 1) - first_;
            SendMessageW(rows_, LB_SETCARETINDEX, item, FALSE);
            SendMessageW(rows_, LB_SETSEL, TRUE, item);
            select(first_ + item);
        } else {
            select(std::nullopt);
        }
    }

    void set_status(const wchar_t* message) const { SetWindowTextW(status_, message); }

    void select(std::optional<std::size_t> row) {
        cancel_preview();
        current_ = row;
        clip_.reset();
        SetWindowTextW(path_, row ? model_.audio(*row).c_str() : L"");
        updating_text_ = true;
        SetWindowTextW(text_, row ? wide(model_.text(*row)).c_str() : L"");
        updating_text_ = false;
        EnableWindow(text_, row.has_value());
        EnableWindow(play_, row.has_value());
        EnableWindow(seek_, FALSE);
        EnableWindow(split_, FALSE);
        cursor_ = 0;
        update_timeline();
    }

    std::vector<std::size_t> selection() const {
        const auto count = SendMessageW(rows_, LB_GETSELCOUNT, 0, 0);
        if (count <= 0) return {};
        std::vector<int> items(static_cast<std::size_t>(count));
        const auto copied = SendMessageW(rows_, LB_GETSELITEMS, items.size(), reinterpret_cast<LPARAM>(items.data()));
        if (copied == LB_ERR) throw std::runtime_error(gsv::i18n::gsv_caption("无法读取选中条目"));
        std::vector<std::size_t> result;
        for (LRESULT i = 0; i < copied; ++i) result.push_back(first_ + items[i]);
        return result;
    }

    void cancel_preview() {
        decode_.cancel();
        playback_.stop();
    }

    void play() {
        if (!current_) return;
        if (!clip_) {
            const auto path = model_.playback_audio(*current_);
            set_status(wide(gsv::i18n::gsv_caption("正在解码试听音频")).c_str());
            decode_.submit([path](std::stop_token stop) {
                if (stop.stop_requested()) return core::DecodedAudio{};
                auto clip = core::decode_audio(path);
                if (clip.samples.empty() || clip.sample_rate <= 0)
                    throw std::runtime_error(gsv::i18n::gsv_caption("此音频没有可用采样"));
                return clip;
            });
            return;
        }
        playback_.start(*clip_, cursor_);
        set_status(wide(gsv::i18n::gsv_caption("正在播放")).c_str());
    }

    void poll_preview() {
        auto result = decode_.poll();
        if (!result) return;
        if (result->second) {
            set_status(wide(gsv::i18n::gsv_caption("试听失败")).c_str());
            std::rethrow_exception(result->second);
        }
        clip_ = std::move(result->first);
        EnableWindow(seek_, TRUE);
        EnableWindow(split_, TRUE);
        update_timeline();
        play();
    }

    void update_timeline() const {
        if (!clip_ || clip_->samples.empty()) {
            SetWindowTextW(time_, wide(gsv::i18n::gsv_caption("试听后显示时长")).c_str());
            SendMessageW(seek_, TBM_SETPOS, TRUE, 0);
            return;
        }
        const auto length = clip_->samples.size();
        const auto position = std::min(cursor_, length);
        const auto rate = static_cast<double>(clip_->sample_rate);
        SetWindowTextW(time_, wide(gsv::i18n::gsv_format("{:.3f} 秒 / {:.3f} 秒", position / rate, length / rate)).c_str());
        SendMessageW(seek_, TBM_SETPOS, TRUE, static_cast<LPARAM>(static_cast<double>(position) * kTimelineRange / length));
    }

    void save() {
        model_.save();
        set_status(wide(gsv::i18n::gsv_caption("已保存标注")).c_str());
    }

    void command(int id, int notification) {
        switch (id) {
            case kRows:
                if (notification == LBN_SELCHANGE) {
                    const auto caret = SendMessageW(rows_, LB_GETCARETINDEX, 0, 0);
                    if (caret != LB_ERR && current_ != first_ + caret) select(first_ + caret);
                }
                break;
            case kText:
                if (notification == EN_CHANGE && current_ && !updating_text_) {
                    model_.set_text(*current_, utf8::to_utf8(window_text(text_)));
                    set_status(wide(gsv::i18n::gsv_caption("有未保存的更改")).c_str());
                }
                break;
            case kBack:
                first_ = first_ >= page_size_ ? first_ - page_size_ : 0;
                refresh_rows(first_);
                break;
            case kNext:
                first_ += page_size_;
                refresh_rows(first_);
                break;
            case kInvert: {
                const auto count = SendMessageW(rows_, LB_GETCOUNT, 0, 0);
                for (LRESULT i = 0; i < count; ++i) {
                    SendMessageW(rows_, LB_SETSEL, SendMessageW(rows_, LB_GETSEL, i, 0) == 0, i);
                }
                break;
            }
            case kSave: save(); break;
            case kPlay: play(); break;
            case kStop:
                if (const auto position = playback_.position()) cursor_ = *position;
                cancel_preview();
                update_timeline();
                set_status(wide(gsv::i18n::gsv_caption("播放已停止")).c_str());
                break;
            case kSplit: {
                const auto selected = selection();
                if (selected.size() != 1 || selected.front() != current_) {
                    throw std::invalid_argument(gsv::i18n::gsv_caption("请选中一条音频并设置试听位置"));
                }
                const auto row = selected.front();
                if (!clip_) return;
                const auto rate = clip_->sample_rate;
                const auto seconds = static_cast<double>(cursor_) / rate;
                model_.split(row, seconds);
                refresh_rows(row + 1);
                set_status(wide(gsv::i18n::gsv_caption("已拆分。请保存标注")).c_str());
                break;
            }
            case kMerge: {
                const auto selected = selection();
                const auto input = window_text(gap_);
                wchar_t* end = nullptr;
                const auto gap = std::wcstod(input.c_str(), &end);
                if (selected.size() < 2 || end == input.c_str() || *end || !std::isfinite(gap) || gap < 0 || gap > 2) {
                    throw std::invalid_argument(gsv::i18n::gsv_caption("合并需要至少两条音频，间隔应在 0 至 2 秒内"));
                }
                model_.merge(selected, gap);
                refresh_rows(selected.front());
                set_status(wide(gsv::i18n::gsv_caption("已合并。请保存标注")).c_str());
                break;
            }
            case kDelete: {
                const auto selected = selection();
                if (selected.empty()) throw std::invalid_argument(gsv::i18n::gsv_caption("请选中要删除的条目"));
                model_.erase(selected);
                refresh_rows(selected.front());
                set_status(wide(gsv::i18n::gsv_caption("已删除选中条目。请保存标注")).c_str());
                break;
            }
        }
    }

    LRESULT handle(UINT message, WPARAM wparam, LPARAM lparam) {
        switch (message) {
            case WM_CREATE: {
                create();
                RECT bounds{};
                GetClientRect(window_, &bounds);
                layout(bounds.right, bounds.bottom);
                return 0;
            }
            case WM_GETMINMAXINFO: {
                auto* limits = reinterpret_cast<MINMAXINFO*>(lparam);
                limits->ptMinTrackSize = {740, 390};
                return 0;
            }
            case WM_SIZE: if (status_) layout(LOWORD(lparam), HIWORD(lparam)); return 0;
            case WM_COMMAND: command(LOWORD(wparam), HIWORD(wparam)); return 0;
            case WM_HSCROLL:
                if (clip_ && reinterpret_cast<HWND>(lparam) == seek_) {
                    playback_.stop();
                    const auto size = clip_->samples.size();
                    cursor_ = static_cast<std::size_t>(SendMessageW(seek_, TBM_GETPOS, 0, 0) * (static_cast<double>(size) / kTimelineRange));
                    update_timeline();
                }
                return 0;
            case WM_TIMER:
                if (closing_) return 0;
                if (shutdown_.stop_requested()) {
                    SendMessageW(window_, WM_CLOSE, 0, 0);
                    return 0;
                }
                poll_preview();
                if (const auto position = playback_.position()) {
                    cursor_ = *position;
                    update_timeline();
                }
                return 0;
            case WM_CLOSE:
                if (closing_) return 0;
                cancel_preview();
                closing_ = true;
                if (model_.unsaved()) {
                    const int choice = MessageBoxW(window_, wide(gsv::i18n::gsv_caption("保存本次标注更改？")).c_str(), wide(gsv::i18n::gsv_caption("GPT-SoVITS 标注")).c_str(),
                                                   (shutdown_.stop_requested() ? MB_YESNO : MB_YESNOCANCEL) | MB_ICONQUESTION);
                    closing_ = false;
                    if (choice == IDCANCEL) return 0;
                    if (choice == IDYES) save();
                }
                DestroyWindow(window_);
                return 0;
            case WM_DESTROY:
                KillTimer(window_, 1);
                cancel_preview();
                return 0;
            default: return DefWindowProcW(window_, message, wparam, lparam);
        }
    }

    AnnotationWindowModel model_;
    std::size_t first_;
    std::size_t page_size_;
    HWND window_{}, rows_{}, text_{}, back_{}, next_{}, page_{}, save_{}, path_{}, time_{}, seek_{}, play_{},
         stop_{}, split_{}, gap_label_{}, gap_{}, merge_{}, remove_{}, invert_{}, status_{};
    std::optional<std::size_t> current_;
    std::optional<core::DecodedAudio> clip_;
    Playback playback_;
    std::stop_token shutdown_;
    bool closing_ = false;
    tasks::Latest<core::DecodedAudio> decode_;
    std::size_t cursor_ = 0;
    bool updating_text_ = false;
    std::string creation_failure_;
};

}  // namespace

// GUI self-test only. Never send a command to an editor in another process.
bool exercise_annotation_window() {
    HWND window = nullptr;
    while ((window = FindWindowExW(nullptr, window, L"GsvAnnotationEditor", nullptr)) != nullptr) {
        DWORD pid = 0;
        const auto thread = GetWindowThreadProcessId(window, &pid);
        if (pid != GetCurrentProcessId() || thread == GetCurrentThreadId() || !IsWindowVisible(window)) continue;
        // The paired commands invalidate any queued decoder result before playback.
        PostMessageW(window, WM_COMMAND, kPlay, 0);
        PostMessageW(window, WM_COMMAND, kStop, 0);
        PostMessageW(window, WM_COMMAND, kSave, 0);
        PostMessageW(window, WM_CLOSE, 0, 0);
        return true;
    }
    return false;
}

void show_annotation_window(gsv::train::AnnotationWindowModel model, std::size_t start, std::size_t page_size,
                            std::stop_token stop) {
    AnnotationWindow(std::move(model), start, page_size).run(stop);
}

}  // namespace voc::ui

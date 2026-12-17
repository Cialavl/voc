export module voc.gui.annotation_session;
import std;
import voc.tasks.tasks;
import voc.workflows.workshop.data_job;
import gsv.utf8.paths;

export namespace voc::ui::annotation {
using gsv::train::AnnotationWindowModel;

enum class Action { Open, Page, Split, Merge, Delete, Save };

struct Row {
    std::string name, path, text;
    std::filesystem::path preview;
    bool edited = false;
};

struct Page {
    std::size_t first = 0, total = 0, focus = 0, page_size = 0;
    bool dirty = false;
    std::vector<Row> rows;
};

struct Request {
    Action action;
    std::size_t focus;
    std::vector<std::size_t> selected;
    std::vector<std::pair<std::size_t, std::string>> edits;
    double seconds = 0;
};

struct Reply {
    Page page;
    std::string error;
};

Page load_page(AnnotationWindowModel& model, std::size_t focus, std::size_t count) {
    Page page;
    page.page_size = count;
    page.total = model.size();
    page.dirty = model.unsaved();
    if (page.total == 0) return page;
    focus = std::min(focus, page.total - 1);
    page.first = focus / count * count;
    page.focus = focus - page.first;
    const auto end = std::min(page.total, page.first + count);
    for (auto i = page.first; i < end; ++i) {
        const auto path = model.audio(i);
        page.rows.push_back({gsv::utf8::to_utf8(path.filename()), gsv::utf8::to_utf8(path), model.text(i), model.playback_audio(i)});
    }
    return page;
}

Page apply_request(AnnotationWindowModel& model, Request& request, std::size_t count) {
    for (auto& [index, text] : request.edits) model.set_text(index, std::move(text));
    auto focus = request.focus;
    switch (request.action) {
    case Action::Page: break;
    case Action::Split:
        model.split(focus, request.seconds);
        ++focus;
        break;
    case Action::Merge:
        focus = request.selected.front();
        model.merge(request.selected, request.seconds);
        break;
    case Action::Delete:
        focus = request.selected.front();
        model.erase(request.selected);
        break;
    case Action::Save: model.save(); break;
    case Action::Open: std::unreachable();
    }
    return load_page(model, focus, count);
}

// AnnotationWindowModel 的回调引用后台栈上的会话。只有该线程访问模型，
// 主线程持有当前页和未提交的文本，每次只提交一项操作。
struct Session {
    std::mutex mutex;
    std::condition_variable_any wake;
    bool closed = false;
    std::optional<Request> pending;
    std::optional<Reply> reply;
    std::move_only_function<void() noexcept> on_reply;
    tasks::Latest<std::string> worker;

    void run(AnnotationWindowModel model, std::size_t start, std::size_t count, std::stop_token stop) {
        Reply next{load_page(model, start, count)};
        for (;;) {
            std::unique_lock lock(mutex);
            reply.emplace(std::move(next));
            lock.unlock();
            on_reply();
            lock.lock();
            wake.wait(lock, stop, [&] { return closed || pending.has_value(); });
            if (closed || stop.stop_requested()) return;
            auto request = std::exchange(pending, std::nullopt);
            lock.unlock();
            try {
                next = {apply_request(model, *request, count)};
            } catch (const std::exception& error) {
                next = {{}, error.what()};
            }
        }
    }

    void submit(Request request) {
        std::lock_guard lock(mutex);
        pending.emplace(std::move(request));
        wake.notify_one();
    }

    std::optional<Reply> poll() {
        std::lock_guard lock(mutex);
        return std::exchange(reply, std::nullopt);
    }

    void finish() {
        std::lock_guard lock(mutex);
        closed = true;
        wake.notify_one();
    }
};

} // namespace voc::ui::annotation

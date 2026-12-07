#pragma once

#include "ui/pages.h"

#include <mutex>
#include <thread>

namespace voc::ui {

class GsvAsrPanel {
public:
    explicit GsvAsrPanel(App& app);
    void draw(const Rect& rect);
    std::string last_manifest() const;

private:
    using BackendOptions = mk::HBox<mk::Id("asrBackends"), mk::Label<mk::Id("backendLabel")>,
        mk::Combo<mk::Id("backend")>, mk::Label<mk::Id("sizeLabel")>, mk::Combo<mk::Id("size")>,
        mk::Label<mk::Id("precisionLabel")>, mk::Combo<mk::Id("precision")>>;
    using Parameters = mk::HBox<mk::Id("asrParameters"),
        mk::Label<mk::Id("languageLabel")>, mk::Combo<mk::Id("language")>,
        mk::Label<mk::Id("deviceLabel")>, mk::Combo<mk::Id("device")>,
        mk::CheckBox<mk::Id("vadEnabled")>>;
    using Actions = mk::HBox<mk::Id("asrActions"), mk::Button<mk::Id("run")>, mk::Button<mk::Id("cancel")>>;
    using Form = mk::VBox<mk::Id("asrForm"), SectionTitle<mk::Id("title")>,
        PathRow<mk::Id("input")>, BackendOptions, PathRow<mk::Id("model")>, PathRow<mk::Id("ct2Model")>,
        PathRow<mk::Id("funasrModel")>, PathRow<mk::Id("output")>,
        Parameters, PathRow<mk::Id("vad")>, Actions, mk::ProgressBar<mk::Id("progress")>,
        mk::TextWrapped<mk::Id("status")>, PathRow<mk::Id("manifest")>>;
    using Scroll = mk::ScrollArea<mk::Id("asrScroll"), Form>;
    mk::Card<mk::Id("asrCard"), Scroll> panel_;
    App& app_;
    std::string input_, model_, ct2_model_, funasr_models_, output_, vad_;
    std::vector<std::string> languages_;
    std::vector<const char*> language_labels_;
    std::vector<const char*> nano_language_labels_;
    int language_ = 0, device_ = 0;
    int nano_language_ = 0;
    int backend_ = 0, size_ = 5, precision_ = 0;
    bool use_vad_ = true;

    struct Status {
        bool running = false;
        bool cancelling = false;
        std::size_t finished = 0, total = 0;
        std::string message;
        std::string last_error;
        std::string backend;
        std::string manifest;
    };
    mutable std::mutex mutex_;
    Status status_;
    std::jthread worker_;

    void start();
    void cancel();
    std::string ct2_path() const;
};

} // namespace voc::ui

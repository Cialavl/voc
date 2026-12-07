#pragma once

#include "ui/pages.h"

#include <mutex>
#include <thread>

namespace voc::ui {

class GsvPreparePanel {
public:
    explicit GsvPreparePanel(App& app);
    void draw(const Rect& rect, const std::string& suggested_manifest);
    std::string latest_dataset();

private:
    using Parameters = mk::HBox<mk::Id("prepareParameters"),
        mk::Label<mk::Id("deviceLabel")>, mk::Combo<mk::Id("device")>,
        mk::Label<mk::Id("workersLabel")>, mk::SliderInt<mk::Id("workers")>>;
    using Experiment = mk::HBox<mk::Id("experiment"), mk::Label<mk::Id("label")>, mk::InputTextString<mk::Id("name")>>;
    using Actions = mk::HBox<mk::Id("prepareActions"), mk::Button<mk::Id("run")>, mk::Button<mk::Id("cancel")>>;
    using Form = mk::VBox<mk::Id("prepareForm"),
        SectionTitle<mk::Id("title")>, PathRow<mk::Id("input")>, PathRow<mk::Id("audioRoot")>,
        PathRow<mk::Id("output")>, Experiment, PathRow<mk::Id("models")>, PathRow<mk::Id("frontend")>,
        Parameters, mk::InputTextString<mk::Id("shards")>, Actions, mk::ProgressBar<mk::Id("progress")>, mk::TextWrapped<mk::Id("status")>,
        PathRow<mk::Id("dataset")>>;
    using Scroll = mk::ScrollArea<mk::Id("prepareScroll"), Form>;
    mk::Card<mk::Id("prepareCard"), Scroll> panel_;
    App& app_;
    std::string input_, audio_root_, output_, models_, frontend_;
    bool manual_input_ = false;
    int device_ = 0, workers_ = 2;

    struct Status {
        bool running = false;
        bool cancelling = false;
        std::size_t finished = 0, total = 0;
        std::string message, last_error, dataset;
    };
    std::mutex mutex_;
    Status status_;
    std::jthread worker_;

    void start();
    void cancel();
};

} // namespace voc::ui

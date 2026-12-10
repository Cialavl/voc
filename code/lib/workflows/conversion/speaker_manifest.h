#pragma once

#include "lib/tasks/tasks.h"

#include <string>
#include <vector>

namespace voc {

struct SpeakerRowDraft {
    std::string path;
    std::string name;
    std::string id;
    std::string repeat;
};

struct SpeakerManifestUpdate {
    std::vector<SpeakerRowDraft> rows;
    std::string message;
    bool saved = false;
};

struct SpeakerManifestJob {
    void load(std::string path);
    void save(std::string path, std::vector<SpeakerRowDraft> rows);
    void cancel();
    std::optional<SpeakerManifestUpdate> poll();
    bool busy() const { return busy_; }

private:
    tasks::Latest<SpeakerManifestUpdate> task_;
    bool busy_ = false;
};

} // namespace voc

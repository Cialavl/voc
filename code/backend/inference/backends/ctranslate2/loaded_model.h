#pragma once
#include <ctranslate2/models/model.h>
#include <memory>
#include <vector>

namespace voc::ct2_backend {
struct LoadedModel {
    std::vector<std::shared_ptr<const ctranslate2::models::Model>> replicas;
};
}

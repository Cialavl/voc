#pragma once

#include <format>
#include <string>
#include <string_view>

namespace gsv::i18n {

// The source WebUI reads the process language setting once at startup.
std::string_view gsv_ui_language();
const char* gsv_translation(std::string_view language, const char* source_key);
const char* gsv_caption(const char* native_caption, const char* source_key = nullptr);

template<class... Args>
std::string gsv_format(const char* caption, Args&&... args) {
    return std::vformat(gsv_caption(caption), std::make_format_args(args...));
}

}

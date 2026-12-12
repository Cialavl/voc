module;
#include <boost/json.hpp>

module voc.data.annotation;
import std;

namespace voc::data {
std::pair<std::string, std::string> read_annotation(const std::string& line, const std::string& path_key,
                                                    const std::string& text_key) {
    const auto row = boost::json::parse(line);
    const auto& audio = row.as_object().at(path_key).as_string();
    const auto& text = row.as_object().at(text_key).as_string();
    return {{audio.data(), audio.size()}, {text.data(), text.size()}};
}

std::string write_annotation(const std::string& line, const std::string& path_key, const std::string& audio,
                             const std::string& text_key, const std::string& text) {
    auto row = boost::json::parse(line);
    row.as_object()[path_key] = audio;
    row.as_object()[text_key] = text;
    return boost::json::serialize(row);
}
}

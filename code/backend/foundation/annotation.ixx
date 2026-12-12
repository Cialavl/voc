export module voc.data.annotation;
import std;

export namespace voc::data {
std::pair<std::string, std::string> read_annotation(const std::string& line, const std::string& path_key,
                                                    const std::string& text_key);
std::string write_annotation(const std::string& line, const std::string& path_key, const std::string& audio,
                             const std::string& text_key, const std::string& text);
}

module voc.inference.longcat;
import std;
import tvlib.runtime;

namespace voc::inference::longcat {

double estimate_seconds(std::string_view text, double max_seconds) {
    return tvlib::estimate_seconds(text, max_seconds);
}

} // namespace voc::inference::longcat

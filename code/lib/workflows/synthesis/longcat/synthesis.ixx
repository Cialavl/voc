export module voc.synthesis.longcat;
import std;
import voc.inference.longcat;

export namespace voc::synthesis::longcat {

using inference::longcat::Events;
using inference::longcat::Level;
using inference::longcat::Request;
using inference::longcat::Result;

Result synthesize_file(const Request& request, const Events& events, std::stop_token stop = {}) {
    return inference::longcat::synthesize(request, events, stop);
}

} // namespace voc::synthesis::longcat

export module voc.tests.workshop;
import std;
import voc.workflows.workshop.voice_export;

export extern "C++" {
namespace voc::vocsp {
int self_test(const Events& events, std::string_view media_probe = {}, std::string_view whisper_model = {});
}
}

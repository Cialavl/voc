module voc.workflows.app_feedback;
import std;

namespace voc {

void AppFeedback::set_status(std::string text) {
	status = std::move(text);
}

void AppFeedback::toast(std::string text) {
	pending_toast_ = text;
	set_status(std::move(text));
}

std::string AppFeedback::take_toast() {
	std::string s;
	s.swap(pending_toast_);
	return s;
}

} // namespace voc

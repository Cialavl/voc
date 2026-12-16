export module voc.workflows.app_feedback;
import std;

export namespace voc {

// 管理状态栏文案与一次性轻提示（toast）。
class AppFeedback {
public:
	// 更新底部状态栏文案。
	void set_status(std::string text);
	// 轻提示：记录待 UI 消费的提示文案，并同步写入状态栏。
	void toast(std::string text);
	// 取出待显示提示（UI 层每帧消费一次；取出后清空）。
	std::string take_toast();
	bool has_pending_toast() const noexcept { return !pending_toast_.empty(); }

	std::string status = "就绪";

private:
	std::string pending_toast_;
};

} // namespace voc

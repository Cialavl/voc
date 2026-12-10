#include "app/gui/platform/dialog_service.h"
#include "lib/foundation/text/text.h"

#include <chrono>
#include <memory>
#include <wrl/client.h>

namespace voc::ui {
namespace {

std::vector<std::string> open_multiple(HWND owner, const std::string& title,
	const std::vector<Mk::wg2::FileDialog::Filter>& filters) {
	if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE))) return {};
	struct Apartment { ~Apartment() { CoUninitialize(); } } apartment;
	using Microsoft::WRL::ComPtr;
	ComPtr<IFileOpenDialog> dialog;
	if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog)))) return {};
	DWORD options = 0;
	if (FAILED(dialog->GetOptions(&options)) ||
		FAILED(dialog->SetOptions(options | FOS_ALLOWMULTISELECT | FOS_FORCEFILESYSTEM | FOS_FILEMUSTEXIST))) return {};
	dialog->SetTitle(utf8_to_wide(title).c_str());
	std::vector<std::pair<std::wstring, std::wstring>> labels;
	for (const auto& filter : filters) labels.emplace_back(utf8_to_wide(filter.name), utf8_to_wide(filter.pattern));
	std::vector<COMDLG_FILTERSPEC> specs;
	for (const auto& [name, pattern] : labels) specs.push_back({name.c_str(), pattern.c_str()});
	if (!specs.empty()) dialog->SetFileTypes(static_cast<UINT>(specs.size()), specs.data());
	if (FAILED(dialog->Show(owner))) return {};
	ComPtr<IShellItemArray> items;
	DWORD count = 0;
	if (FAILED(dialog->GetResults(&items)) || FAILED(items->GetCount(&count))) return {};
	std::vector<std::string> paths;
	paths.reserve(count);
	for (DWORD index = 0; index < count; ++index) {
		ComPtr<IShellItem> item;
		PWSTR raw = nullptr;
		if (FAILED(items->GetItemAt(index, &item)) || FAILED(item->GetDisplayName(SIGDN_FILESYSPATH, &raw))) return {};
		const std::unique_ptr<wchar_t, decltype(&CoTaskMemFree)> path(raw, &CoTaskMemFree);
		paths.push_back(wide_to_utf8(path.get()));
	}
	return paths;
}

} // namespace

void DialogService::pick_files(std::function<void(std::vector<std::string>)> cb, const char* title,
	std::vector<Mk::wg2::FileDialog::Filter> filters) {
	if (busy()) return;
	on_files_ = std::move(cb);
	multi_result_ = std::async(std::launch::async, open_multiple, GetActiveWindow(),
		std::string(title), std::move(filters));
}

void DialogService::poll_files() {
	if (!multi_result_.valid() || multi_result_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
	auto paths = multi_result_.get();
	auto callback = std::exchange(on_files_, {});
	if (!paths.empty() && callback) callback(std::move(paths));
}

DialogService& dialogs() {
	static DialogService service;
	return service;
}

} // namespace voc::ui

#include <windows.h>
#include <shellapi.h>
#include <cstdio>
#include <io.h>
import std;
import voc.cli;

import voc.gui.application;
import voc.gui.startup_hooks;

namespace {
// 同一个 exe 的两种入口：无参数 → GUI；带子命令 → 控制台 CLI。
bool cli_requested(int count, wchar_t** arguments) {
	return count > 1 && arguments != nullptr;
}

void prepare_cli_console() {
	// 注意：不能对同一个日志文件再 freopen 一次给 stderr——UCRT 会以 EACCES(13) 失败，
	// 并把 stderr 留在无效状态；之后 whisper 等库向 stderr 打印日志就会触发 CRT fastfail。
	// 统一用 _dup2 让 stderr 复用 stdout 的文件描述符（共享文件指针）。
	auto redirect_both = [](const char* path) {
		FILE* stream = nullptr;
		if (freopen_s(&stream, path, "w", stdout) != 0) return;
		_dup2(_fileno(stdout), _fileno(stderr));
	};
	if (const char* log = std::getenv("VOC_CLI_LOG"); log && *log) {
		redirect_both(log);
		SetConsoleOutputCP(CP_UTF8);
		return;
	}
	if (!AttachConsole(ATTACH_PARENT_PROCESS)) AllocConsole();
	redirect_both("CONOUT$");
	FILE* stream = nullptr;
	freopen_s(&stream, "CONIN$", "r", stdin);
	SetConsoleOutputCP(CP_UTF8);
	SetConsoleCP(CP_UTF8);
}

} // namespace

int main() {
	int argument_count = 0;
	if (LPWSTR* arguments = CommandLineToArgvW(GetCommandLineW(), &argument_count)) {
		const bool cli = cli_requested(argument_count, arguments);
		LocalFree(arguments);
		if (cli) {
			prepare_cli_console();
			return voc_cli_main();
		}
	}
	if (std::getenv("VOC_REALTIME_SELFTEST")) return voc::ui::run_realtime_check();
	return voc::ui::run_desktop(std::getenv("VOC_GUI_SELFTEST"));
}

#pragma once

// voc.exe 的命令行入口（无参数启动 GUI，带子命令时走这里）。
// 实现位于 src/tools/voc_tool_main.cpp，与 GUI 共用 voc_core / vocsp / tvlib。
int voc_cli_main();

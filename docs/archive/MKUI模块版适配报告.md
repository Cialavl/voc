# 模块版 MKUI 适配报告

2026-12-12，在 Windows x64 Release 工作台上复测后，新版 MKUI 已满足本次验证的界面需求。上一版报告中的静态标签黑块和日韩字体回退接口缺失两项问题均已解决。另修复了工作台按界面语言跳过字体配置的问题，中文界面也能显示韩文切片。

## 构建与字体

本次使用 `C:/Cpp_Libs/mt/lib/Release/mkui` 的安装包，通过 `import mkui;` 和 `Mk::mkui` 构建。新旧包的 CMake 版本均为 `0.1.0`。本次使用的 `lib/imgui_mk.lib` 的 SHA-256 为 `ca28c1902c1b1172f344e5c1eda79ebff4961a5aaac858f566f0a87be2b71031`。

工作台用公开接口 `setFontFallbacks` 为普通和等宽字体注册系统的 MS Gothic（`msgothic.ttc`）和 Malgun Gothic（`malgun.ttf`）。韩语界面优先使用 Malgun Gothic，其他界面优先使用 MS Gothic。构建只需要 MKUI 安装包提供的模块和目标。运行时的字形覆盖取决于本机安装的字体，本次测试机装有上述两种字体。[字体配置](../../code/app/gui/platform/locale_font.cpp)

## 验证结果

| 范围 | 测试与结果 |
| --- | --- |
| 静态标签 | 同一中文项目分别使用默认缓存和 `MKUI_NO_GEOMETRY_CACHE=1` 运行。默认组记录 681 次缓存命中，对照组为 0。100% 和 125% 字号下，深浅主题的“台词脚本”标题分别与对应对照组逐像素一致。 |
| 缓存与滚动 | MKUI 自带的 9 项几何缓存测试全部通过，覆盖图集纹理重新绑定、子窗口滚动范围及动态添加控件后的回放。 |
| 多语界面 | 中文和日语使用 1760 × 1040，韩语使用 1240 × 850。每组均生成 15 张不同的非空页面截图。韩语和日语 GSV 页抽查的标签区域均与此前正确显示的截图逐像素一致。 |
| 混合语种切片 | 同一份 4 秒音频包含韩文和日文两条切片。修复前在中文界面可复现韩文显示为问号，修复后发布程序能同时显示两条原文。三种界面下均导出 2 条 LongCat WAV 和 2 条 GSV WAV，回读切片 JSON 均保留两条原文。 |
| 发布验证 | `voc_runtime_checks` 通过后台任务、音频处理和 Whisper 缓存键检查。`voc_package` 构建成功，发布程序与构建输出的 SHA-256 一致。发布程序通过 `voc selftest --probe`，并复测了中文界面的页面截图和切片导出。 |

下图截自本次发布程序的中文切片页。

![中文切片列表同时显示韩文和日文](../images/MKUI-混合语种切片.png)

此前版本的原生窗口验证覆盖了 144 DPI 的窗口标题、图标、客户区尺寸持久化，以及 RVC 在最小化期间的完成通知。本轮复测集中在缓存和字体。[旧版标签黑块对照](../images/MKUI-标签缓存对照.png) · 此前的最小化通知计时（历史路径 `../out/build/rvc-completion/mkui-modules-minimized/rvc-epoch-3-timings.json`）

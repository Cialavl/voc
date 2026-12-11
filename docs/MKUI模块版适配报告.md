# 模块版 MKUI 适配报告

2026-12-12。工作台已适配本机安装的 `Mk::mkui`（CMake 包版本 `0.1.0`，对应本地源码提交 `4738ff5`，Dear ImGui `1.92.9b`）。页面、控件、主题和字形表均通过 `import mkui;` 编译。模板控件树、分区滚动、音频画布和主窗口已在 Windows x64 Release 上运行。当前 SDK 有以下两项影响交付的限制。

## 静态文字的几何缓存

使用默认缓存时，首次绘制后的静态标签在后续帧显示为黑块。深浅主题均可复现，同页的按钮文字仍然可读。以 1760 × 1040 的“声音克隆”浅色页为例，左上角“台词脚本”标题区域（左上角坐标 332、123，宽 103、高 44 像素）出现 1,333 个纯黑像素。关闭缓存后该区域恢复到更新前的 194 种颜色，逐像素一致。

![更新前、模块版默认缓存和关闭缓存时的同一标题](images/MKUI-标签缓存对照.png)

MKUI 的 `widget_support.cpp` 在 `endGeometryRecord` 中只保存 `TexRef._TexID`，回放时据此重建纹理引用。ImGui 1.92 的动态字体图集还通过 `_TexData` 引用纹理。工作台目前在 GUI 启动、创建窗口前设置进程环境变量 `MKUI_NO_GEOMETRY_CACHE=1`。静态控件每次出帧都重新提交绘制几何，额外帧耗时尚未量化。[工作台启动入口](../code/app/gui/application.cpp)

上游修复时需要保留动态纹理引用的有效期，并在图集重建时丢弃旧缓存。复验可在移除上述工作台设置后运行 `VOC_GUI_SELFTEST`，对照默认缓存与禁用缓存的 `page0-light.bmp`，同时验证滚动、切换字号和主题后的标签。

## 日韩字体回退

`setFontLoader` 提供回调，`setExtraGlyphs` 接受字形范围。SDK 未提供加载指定字体文件并合并到当前图集的操作。单凭字形范围无法补出主字体缺少的韩文或日文字形。

当前发布版使用独立字体适配文件，构建时读取与 MKUI 匹配的 Dear ImGui 头，运行时将系统的 `malgun.ttf` 或 `msgothic.ttc` 合并到微软雅黑。普通页面只依赖公开模块。仅安装 MKUI SDK 的构建会提示此限制并使用默认字体，日韩文字覆盖取决于该字体。上游如提供按顺序加载主字体和回退字体文件的接口，工作台即可移除这项额外编译依赖。[字体适配](../code/app/gui/platform/locale_font.cpp) · [构建配置](../code/app/gui/platform/dependencies.cmake)

## 本机验收

| 范围 | 实测结果 |
| --- | --- |
| 页面与文字 | 中文、日语各以 1760 × 1040 启动，韩语以 1240 × 850 启动。每组 15 张非空且互不相同的截图，覆盖深浅主题、工坊双视图和帮助弹窗。逐图核对了 GSV 页的日韩标签与下拉项。 |
| 切片编辑 | 载入 4 秒 WAV 和两个切点，绘出波形、频谱与切片边界。每组均导出 2 条 LongCat WAV、2 条 GSV WAV，并回读切点数量。 |
| 原生窗口与缩放 | 标题、DWM 主题与训练消息使用 HWND，图标使用 GLFW，截图从当前窗口的 OpenGL 前缓冲读取。在 144 DPI、应用字号 125% 下读回标题“声匠 · GSV › 语音合成”及大小两个图标。调整窗口后关闭，保存的 1368 × 924 与 Win32 实测客户区一致。 |
| 最小化期间的后台消息 | RVC 从第 2 轮断点续跑，第 3 轮产物写完后约 0.44 秒，在窗口仍最小化时收到完成状态，恢复窗口后成功抓帧。 |
| 后台与音频 | `voc_runtime_checks` 通过独立任务、过期结果、失败与取消、波形、重采样及 Whisper 缓存键检查。 |
| 仅安装 SDK | 配置时传入空的 `-DVOC_MKUI_IMGUI_INCLUDE_DIR:PATH=`，构建和 GUI 自测通过。实测 GSV 页的韩文标签显示为问号，启用配套头文件构建后可读。 |
| 发布包 | `voc_package` 构建完成，`dist/voc/voc.exe` 与构建输出的 SHA-256 一致。发布包通过 `voc selftest --probe`，并再次通过窄屏韩语截图和切片导出检查。 |

三组运行使用各自的设置目录。[中文抓帧](../out/build/mkui-adaptation/final-zh/frames) · [韩语抓帧](../out/build/mkui-adaptation/final-ko/frames) · [日语抓帧](../out/build/mkui-adaptation/final-ja/frames) · [最小化通知计时](../out/build/rvc-completion/mkui-modules-minimized/rvc-epoch-3-timings.json)

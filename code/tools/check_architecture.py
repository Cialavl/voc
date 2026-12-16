#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mkvoc 后端架构静态门禁（只读扫描；不构建、不启动 GUI、不导入/执行被扫描代码）。

用法（默认从脚本位置推导仓库根：code/tools/check_architecture.py -> repo）：
    python code/tools/check_architecture.py
        # 默认检查模式：输出规则、理由、统计、baseline 项与新增/未登记违规。
        # 当前债务全部登记时退出 0；存在新增或未登记违规时退出 1；扫描/参数错误退出 2。
    python code/tools/check_architecture.py --root PATH
        # 显式指定仓库根（自检或隔离副本使用）。
    python code/tools/check_architecture.py --update-baseline
        # 仅重写本文件内嵌的 BASELINE 区块（按当前树收缩/登记），然后退出 0。
        # 这是显式的维护动作；默认检查模式绝不会自动改写 baseline。
    python code/tools/check_architecture.py --emit-baseline
        # 把当前树对应的 baseline JSON 打印到 stdout，不写文件（用于人工审阅/diff）。
    python code/tools/check_architecture.py --self-test
        # 在系统临时目录复制 code/backend 与本脚本，仅修改临时副本构造违规，
        # 验证：刷新后的临时基线退出 0；八类合成违规全部检出且退出 1；绝不改真实文件。

内置 baseline 是逐条可审计的现存债务清单（规则 + 文件 + 符号/目标/模块/头），
按规则、文件、键排序；每条记录含匹配键、计数（类型令牌规则）与可选的单独理由。
任何未登记的键、或已登记类型令牌计数增加（新增一次使用）都会成为 NEW 并非零退出。
已消除的债务显示为 stale，可通过 --update-baseline 收缩；baseline 不会自动扩增。

规则（与 build/prior-audit-report.md 二.1-9、五阶段 0/5/6、六及 iteration-1 第 4/5 节对应）：
  ARCH-WF-SRC      workflows 任意 .ixx/.cpp/.h 不得直接 import 或 export import 模型/推理实现层。
                   允许的契约：foundation/tasks/audio/compute/workflows 自己的模块、training 业务模块、
                   显式列出的服务公共 API 模块，以及唯一登记的纯值类型模块
                   voc.models.whisper.common.types（只有 AsrToken/AsrResult/WhisperDecodeOptions）。
                   voc_gsv_contracts 虽名为 contracts，但导出的是 GSV 模型 Engine/Request/Event 公共 API，
                   不属于层间契约；gsv、tvlib.*、voc.models.*、voc.inference.backends.*、运行时加载器等均拒绝。
  ARCH-WF-LINK     workflows 下 CMake 的 target_link_libraries（PUBLIC/PRIVATE/INTERFACE 均检查）
                   不得链接模型、推理服务/后端、训练实现 target。允许：workflows 自己、foundation、
                   tasks、audio、compute 层 target，以及显式登记的模型内纯契约 target。
  ARCH-SVC-INCLUDE inference/service 下任意实现/接口文件不得 #include ML/计算第三方 SDK 头或
                   backend 私有头（如 torch/、c10/、ATen/、ggml*.h、gguf*.h、onnxruntime/、ort、
                   protobuf/.pb.h、ctranslate2/、cuda_runtime.h、boost 等；backend/inference/backends/...）。
                   Windows/DXGI/WRL 等 OS 平台 API 不算本规则所说的第三方推理 SDK。
  ARCH-SVC-TYPE    inference/service 下代码（去注释/字符串/import/include 行后）不得出现
                   torch::、c10::、at::/ATen::、ggml_*/gguf_*、Ort*/ORT_*、onnx::、protobuf/native_onnx::、
                   ctranslate2::、cuda* 运行时 API、boost::、YAML:: 等第三方类型/API。
                   与 ARCH-PUB-TYPE 在 service 公共 .ixx 上可能同时报告，属于两个边界各自失败。
  ARCH-TRAIN-LINK training 下训练业务 target 的 CMake 直接链接具体计算/模型实现 target
                   （inference/ 下 compute 实现、models/ 下非契约实现，或直接链接 voc_torch 等）。
                   允许 training 内部业务 target、compute/foundation/tasks/audio 以及显式登记的模型纯契约。
  ARCH-TORCH-GENERIC 通用 Torch 后端不得包含模型专用实现或依赖。
  ARCH-MODEL-IMPORT models 下源码不得导入推理服务、工作流或训练业务实现。
  ARCH-MODEL-LINK  models 下 CMake 不得直接链接训练业务实现、voc_gpu_runtime 或任一 inference/service 实现
                   target（覆盖原审计的 voc_gpu_runtime 反向链接，并含 ONNX Runtime service 等）。
  ARCH-PUB-TYPE    code/backend 下公共模块接口单元（.ixx 中 export module）的代码区不得出现
                   torch::、c10::、at::/ATen::、ggml_*、gguf_*、Ort*/ORT_*、onnx::、protobuf/native_onnx::、
                   ctranslate2::、cuda 运行时 API、boost、YAML、Direct3D/WRL 等已知第三方类型。
                   统计导出接口及接口单元内的辅助声明（避免在 .ixx 私藏 SDK 类型）；不把注释、字符串、
                   include/import/module 行当违规；第三方 include 由模型层/服务层各自规则与后续清理负责（见局限）。
  ARCH-TRAIN-BOOST training 下源码不得 #include Boost 头。清单/序列化等 JSON 编解码器应放在非 training
                   的序列化适配层（当前为 models/torch/rvc/common/src/io/training_manifest.cpp，由独立
                   目标 voc_rvc_manifest 编译），training 只通过模块接口使用，避免把 Boost 拖进训练层。
  ARCH-GSV-LAYER   compute/gsv/contracts 下每个模块单元必须用 @layer 标记声明所属层次（pure-contract
                   / service-api / adapter-abi / model-runtime）；声明推理服务接口（class Engine/Runner、
                   voc::file_identity/voc::model_files）或插件 C ABI（gsv_gpu_*/gsv_ctc_*/GsvGpu*）的文件
                   必须带对应 @layer 标记，防止把服务/适配器声明重新混回“纯契约”模块。

局限（静态、启发式）：
  - 不做 C++/CMake 语义编译；CMake 只解析本仓库实际使用的直接调用形式（含简单 ALIAS 与 LINK_ONLY）。
    宏拼接、变量生成的 target、未被扫描文件包含的头文件、条件编译分支按文本出现保守计入。
  - 第三方类型识别基于名称模式；模型/后端内部仍允许的原始类型通过 baseline 登记而非隐藏规则。
  - 类型令牌 baseline 以 (文件, 族, 符号) 为键并用 count 计数；同一文件同一令牌新增使用会使
    count 超过登记值而失败；若先手工消除债务却未 --update-baseline，旧 count 会留下少量余量，
    因此收敛后应刷新 baseline（脚本会报告 stale 提醒）。
  - 不检查页面/CLI 绕过服务、不检查线程/任务实现、不检查 target 的传递链接闭包（只检查直接边）、
    不检查数值正确性/ABI/运行行为。规则通过不等于架构重构完成。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_ROOT = SCRIPT_PATH.parents[2]
BACKEND_PREFIX = "code/backend/"

RULE_ORDER = [
    "ARCH-WF-SRC",
    "ARCH-WF-LINK",
    "ARCH-SVC-INCLUDE",
    "ARCH-SVC-TYPE",
    "ARCH-TRAIN-LINK",
    "ARCH-TORCH-GENERIC",
    "ARCH-MODEL-IMPORT",
    "ARCH-MODEL-LINK",
    "ARCH-PUB-TYPE",
    "ARCH-TRAIN-BOOST",
    "ARCH-GSV-LAYER",
]

# fields 是 baseline 匹配键（含文件）；counted=True 的规则另有 count，reason 为可选逐条理由。
RULES = {
    "ARCH-WF-SRC": {
        "title": "workflows 源码不得直接 import/export 模型或推理实现层",
        "why": "workflows 只做编排并调用服务；直接依赖 gsv/tvlib/models/backends/runtime 等实现会把模型/ABI 变化带回业务层。",
        "fields": ("file", "mode", "module"),
    },
    "ARCH-WF-LINK": {
        "title": "workflows 的 CMake 不得链接具体模型/推理/训练实现 target",
        "why": "静态库链接闭包会传播实现层头/符号与重建范围；workflows 应只链接已登记契约，由组合根装配实现。",
        "fields": ("file", "target", "scope", "dependency"),
    },
    "ARCH-SVC-INCLUDE": {
        "title": "inference/service 不得包含第三方推理 SDK 头或 backend 私有头",
        "why": "服务层只编排类型化请求/会话/设备策略；SDK 头与底层实现头应留在 inference/backends 私有实现内部。",
        "fields": ("file", "family", "header"),
    },
    "ARCH-SVC-TYPE": {
        "title": "inference/service 实现不得使用第三方推理/计算类型与 API",
        "why": "torch/c10/ATen/ggml/gguf/ORT/Protobuf/CUDA/CTranslate2 等句柄、张量与调用属于后端适配器；服务层只传项目契约。",
        "fields": ("file", "family", "token"),
        "counted": True,
    },
    "ARCH-TRAIN-LINK": {
        "title": "训练业务 target 不得直链具体计算/模型实现",
        "why": "训练业务只能依赖项目契约与训练内部策略；CPU/CUDA/具体后端由训练服务/组合根选择，否则无法替换后端。",
        "fields": ("file", "target", "scope", "dependency"),
    },
    "ARCH-TORCH-GENERIC": {
        "title": "通用 Torch 后端不得包含模型专用实现或依赖",
        "why": "模型代码归入 models/torch，服务入口归入 inference/service。设备、脚本和并行原语应可跨模型使用。",
        "fields": ("file", "token"),
    },
    "ARCH-MODEL-IMPORT": {
        "title": "模型目录源码不得导入服务、工作流或训练业务实现",
        "why": "模型层是内层实现，不得反向依赖推理服务外壳或业务编排；设备选择/回退/任务协议应上移到服务。",
        "fields": ("file", "mode", "module"),
    },
    "ARCH-MODEL-LINK": {
        "title": "模型目录 CMake 不得反向链接训练业务、推理服务或 GPU 运行时实现",
        "why": "原审计明确模型不得反向链接 voc_gpu_runtime；同一方向上也禁止链接 ONNX Runtime service 等 service 实现 target。",
        "fields": ("file", "target", "scope", "dependency"),
    },
    "ARCH-PUB-TYPE": {
        "title": "公共 .ixx 接口单元不得出现已知第三方类型",
        "why": "跨层接口只传项目值类型/不透明句柄/Pimpl；SDK 类型出现在公共模块接口单元（含辅助声明）会污染导入方依赖闭包，应下沉到 .cpp/私有实现。",
        "fields": ("file", "family", "token"),
        "counted": True,
    },
    "ARCH-TRAIN-BOOST": {
        "title": "training 层源码不得直接包含 Boost 头",
        "why": "训练业务经项目类型/模块接口与计算侧通信；JSON 等序列化编解码器由独立适配目标拥有，直接 include Boost 会把第三方依赖带回训练层。",
        "fields": ("file", "header"),
    },
    "ARCH-GSV-LAYER": {
        "title": "compute/gsv/contracts 的模块单元必须声明 @layer 且与服务/适配器声明一致",
        "why": "该目录同时承载纯值类型契约、推理服务兼容接口与插件 C ABI；不写清层次会让“compute 只保留纯接口”的表述被误用，也容易把 C ABI 结构当层间契约传给业务。",
        "fields": ("file", "layer"),
    },
}

# ---- 显式允许的契约/基础设施（带理由；不属于 baseline 豁免，而是规则定义的一部分） ----
WORKFLOW_ALLOWED_LAYERS = ("workflows/", "foundation/", "tasks/", "audio/", "compute/")
WORKFLOW_SOURCE_ALLOWED_LAYERS = WORKFLOW_ALLOWED_LAYERS + ("training/",)
WORKFLOW_ALLOWED_SHARED_MODULES = {
    "voc.models.whisper.common.types": "models/detail/whisper/types.ixx 只定义 AsrToken/AsrResult/WhisperDecodeOptions 等项目值类型，无实现/SDK 依赖，属于共享 DTO 契约",
}
WORKFLOW_ALLOWED_SERVICE_MODULES = {
    "voc.inference.whisper": "Whisper 推理服务公共 API",
    "voc.inference.service.asr_auxiliary": "FunASR auxiliary 推理服务公共 API",
    "voc.inference.service.funasr": "FunASR 转录服务公共 API",
    "voc.inference.service.rvc": "RVC 推理服务公共 API（rvc_api.ixx）",
    "voc.inference.service.rvc.utilities": "RVC 服务公共工具 API（utilities.ixx）",
    "voc.inference.service.rvc.model_tools": "RVC 模型工具服务公共 API（model_tools.ixx）",
    "voc.inference.service.rvc.cache": "RVC 服务公共缓存键 API（cache.ixx）",
    "voc.inference.service.enhancement.enhancement": "增强服务公共 API（enhancement.ixx）",
    "voc.inference.service.enhancement.denoise": "FRCRN 降噪服务公共 API（denoise.ixx）",
    "voc.inference.service.wav2vec2.ctc_align": "wav2vec2 CTC 对齐服务公共 API",
    "voc.inference.service.whisper.asr_cache": "ASR 缓存服务公共模块（voc_asr_cache）",
    "voc.inference.service.gsv.synthesis_session": "GSV 合成服务会话公共 API（synthesis_session.ixx）",
    "voc.inference.longcat": "LongCat 推理服务公共 API 模块（longcat.ixx，当前为服务边界迁移中）",
    "voc.inference.separation": "RVC 音源分离服务公共 API（separation.ixx）",
    "voc.training.service": "训练服务公共 API（service_api.ixx）",
}
WORKFLOW_ALLOWED_CONTRACT_TARGETS = {
    "voc_rvc_index_contracts": "models 内纯项目索引值类型/API 契约 target（无 SDK/实现）",
    "voc_rvc_paths": "models 内纯项目 UTF-8 路径/核心契约 target（无 SDK/实现）",
    "voc_gsv_frontend_types": "models 内纯项目前端数据类型 target（无 SDK/实现）",
}
TRAIN_ALLOWED_MODEL_CONTRACTS = {
    "voc_gsv_frontend_types": "纯项目前端数据/类型契约（models 内无 SDK 实现）",
    "voc_rvc_index_contracts": "纯项目 RVC 索引契约（models 内无 SDK 实现）",
    "voc_rvc_paths": "纯项目 RVC 路径契约（models 内无 SDK 实现）",
}
# 逐条理由覆盖：只对确属测试支架等特殊债务补充说明；--update-baseline 会保留并重新写入。
REASON_OVERRIDES = {
    ("ARCH-MODEL-LINK", "code/backend/models/torch/rvc/common/CMakeLists.txt", "$" + "{test_target}", "voc_gpu_runtime"):
        "RVC 开发者测试目标（RVC_BUILD_DEV_TESTS 默认 OFF，EXCLUDE_FROM_ALL 风格测试支架）直接链接 voc_gpu_runtime；不是模型生产库链接，单独登记便于审计/后续收敛",
    ("ARCH-MODEL-IMPORT", "code/backend/models/torch/rvc/common/test/test_fcpe.cpp", "import", "voc.inference.service.runtime"):
        "RVC 开发者测试（RVC_BUILD_DEV_TESTS 默认 OFF）直接导入 service runtime 测试 GPU 运行时链路；仅测试支架，单独登记便于审计/后续收敛",
    ("ARCH-MODEL-IMPORT", "code/backend/models/torch/rvc/common/test/test_realtime.cpp", "import", "voc.inference.service.runtime"):
        "RVC 开发者测试（RVC_BUILD_DEV_TESTS 默认 OFF）直接导入 service runtime 测试实时链路；仅测试支架，单独登记便于审计/后续收敛",
}

# ---- 路径/文件常量 ----
SOURCE_SUFFIXES = (".ixx", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".hh", ".inc")
CMAKE_SUFFIXES = ("CMakeLists.txt", ".cmake")

# ---- 注释/字符串剥离 ----
def strip_cpp(text: str, keep_strings: bool) -> str:
    """把 C++ 注释替换为空格（保留换行/偏移）；keep_strings=False 时同时抹掉字符串/字符字面量内容。"""
    out = []
    i = 0
    n = len(text)
    state = 0  # 0 normal, 1 block comment, 2 string, 3 char
    while i < n:
        c = text[i]
        if state == 0:
            if c == "/" and i + 1 < n and text[i + 1] == "/":
                out.append("  ")
                i += 2
                while i < n and text[i] != "\n":
                    out.append(" ")
                    i += 1
                continue
            if c == "/" and i + 1 < n and text[i + 1] == "*":
                out.append("  ")
                i += 2
                state = 1
                continue
            if c == '"':
                if keep_strings:
                    out.append(c)
                else:
                    out.append(" ")
                i += 1
                state = 2
                continue
            if c == "'":
                if keep_strings:
                    out.append(c)
                else:
                    out.append(" ")
                i += 1
                state = 3
                continue
            out.append(c)
            i += 1
        elif state == 1:
            if c == "*" and i + 1 < n and text[i + 1] == "/":
                out.append("  ")
                i += 2
                state = 0
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
        else:
            quote = '"' if state == 2 else "'"
            if c == "\\" and i + 1 < n:
                if keep_strings:
                    out.append(c)
                    out.append(text[i + 1])
                else:
                    out.append("  ")
                i += 2
                continue
            if c == quote:
                if keep_strings:
                    out.append(c)
                else:
                    out.append(" ")
                i += 1
                state = 0
                continue
            if keep_strings:
                out.append(c)
            else:
                out.append("\n" if c == "\n" else " ")
            i += 1
    return "".join(out)


def strip_cmake_comments(text: str) -> str:
    out = []
    i = 0
    n = len(text)
    quoted = False
    while i < n:
        c = text[i]
        if not quoted:
            if c == "#":
                if text.startswith("#[[", i):
                    j = text.find("]]", i + 3)
                    if j < 0:
                        j = n - 2
                    for ch in text[i:j + 2]:
                        out.append("\n" if ch == "\n" else " ")
                    i = j + 2
                    continue
                while i < n and text[i] != "\n":
                    out.append(" ")
                    i += 1
                continue
            if c == '"':
                quoted = True
            out.append(c)
            i += 1
        else:
            if c == "\\" and i + 1 < n:
                out.append(c)
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                quoted = False
            out.append(c)
            i += 1
    return "".join(out)


def parse_cmake_calls(text: str):
    """解析 CMake 命令调用；返回 [{name, line, args:[(text,line)]}]。保留参数原始顺序与行号。"""
    s = strip_cmake_comments(text)
    calls = []
    n = len(s)
    i = 0
    while i < n:
        m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", s[i:])
        if not m:
            break
        start = i + m.start()
        name = m.group(1)
        j = i + m.end()
        depth = 1
        k = j
        quoted = False
        while k < n and depth > 0:
            c = s[k]
            if quoted:
                if c == "\\":
                    k += 2
                    continue
                if c == '"':
                    quoted = False
            else:
                if c == '"':
                    quoted = True
                elif c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
            k += 1
        inside = s[j:k - 1]
        base = j
        args = []
        p = 0
        mlen = len(inside)
        while p < mlen:
            while p < mlen and inside[p].isspace():
                p += 1
            if p >= mlen:
                break
            tstart = p
            q = False
            buf = []
            while p < mlen:
                c = inside[p]
                if q:
                    if c == "\\" and p + 1 < mlen:
                        buf.append(inside[p:p + 2])
                        p += 2
                        continue
                    if c == '"':
                        q = False
                        p += 1
                        continue
                    buf.append(c)
                    p += 1
                    continue
                if c == '"':
                    q = True
                    p += 1
                    continue
                if c.isspace():
                    break
                buf.append(c)
                p += 1
            line = s.count("\n", 0, base + tstart) + 1
            args.append(("".join(buf), line))
        calls.append({"name": name, "line": s.count("\n", 0, start) + 1, "args": args})
        i = k
    return calls


# ---- C++ 模块/import/include 解析 ----
MODULE_DECL_RE = re.compile(r"(?m)^[ \t]*(export\s+)?module\s+([A-Za-z_][\w.]*)\s*;")
IMPORT_RE = re.compile(r"(?m)^[ \t]*(export\s+)?import\s+([^;]+);")
INCLUDE_RE = re.compile(r"(?m)^[ \t]*#[ \t]*include[ \t]*[<\"]([^>\"]+)[>\"]")


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""


def iter_files(root: Path, subdir: str, suffixes):
    base = root / subdir
    if not base.is_dir():
        return
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in suffixes and p.name not in suffixes:
            continue
        yield p


def rel_posix(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def parse_imports(text: str):
    clean = strip_cpp(text, keep_strings=False)
    out = []
    for m in IMPORT_RE.finditer(clean):
        name = " ".join(m.group(2).split())
        if not name or name.startswith(":") or ":" in name:
            continue
        if name == "std" or name == "std.compat" or name.startswith("std."):
            continue
        line = clean.count("\n", 0, m.start()) + 1
        out.append((line, "export" if m.group(1) else "import", name))
    return out


# ---- 第三方类型/头识别 ----
def _rx(pattern: str):
    return re.compile(pattern)


COMMON_TYPE_PATTERNS = [
    ("torch", _rx(r"\btorch::(?:[A-Za-z_]\w*::)*[A-Za-z_]\w*")),
    ("c10", _rx(r"\bc10::(?:[A-Za-z_]\w*::)*[A-Za-z_]\w*")),
    ("ATen", _rx(r"\b(?:at|ATen)::(?:[A-Za-z_]\w*::)*[A-Za-z_]\w*")),
    ("ggml", _rx(r"\bggml_[A-Za-z0-9_]+\b")),
    ("gguf", _rx(r"\bgguf_[A-Za-z0-9_]+\b")),
    ("ort", _rx(r"\bOrt(?:::[A-Za-z_]\w*|[A-Z][A-Za-z0-9_]*)\b|\bORT_[A-Z][A-Z0-9_]*\b")),
    ("onnx", _rx(r"\b(?:onnx|ONNX_NAMESPACE)::[A-Za-z_]\w*|\bONNX_NAMESPACE\b")),
    ("protobuf", _rx(r"\b(?:google::protobuf|protobuf)::[A-Za-z_]\w*|\bgoogle::protobuf\b|\bnative_onnx::[A-Za-z_]\w*")),
    ("ctranslate2", _rx(r"\bctranslate2::[A-Za-z_]\w*")),
    ("cuda", _rx(r"\b(?:cuda[A-Z]\w*|CU[A-Z]\w+|cuda_runtime_api)\b")),
    ("boost", _rx(r"\bboost::[A-Za-z_]\w*")),
    ("yaml", _rx(r"\bYAML::[A-Za-z_]\w*")),
    ("ffmpeg", _rx(r"\b(?:AV[A-Z]\w+|av_[a-z_]+|SwsContext|SwrContext)\b")),
    ("sherpa", _rx(r"\b(?:sherpa::[A-Za-z_]\w*|Sherpa\w*)\b")),
    ("whisper-c", _rx(r"\bwhisper_(?:context|state|token|pos|seq_id|decoder)\b")),
    ("llama-c", _rx(r"\bllama_(?!cpp\b)[a-z][A-Za-z0-9_]*\b")),
    ("ml-other", _rx(r"\b(?:nlohmann|pybind11|fmt|spdlog)::[A-Za-z_]\w*")),
]
PUBLIC_TYPE_PATTERNS = COMMON_TYPE_PATTERNS + [
    ("d3d", _rx(r"\b(?:ID3D\w+|IDML\w+|IDXGI\w+|D3D\w+|ComPtr|Microsoft::WRL)\b")),
]
# 模型/后端/服务代码使用，不含 Direct3D/WRL 平台类型（见模块文档的边界说明）。
SERVICE_TYPE_PATTERNS = COMMON_TYPE_PATTERNS

HDR_FAMILY_RULES = [
    ("backend-private", _rx(r"backend/inference/backends/")),
    ("torch", _rx(r"^(?:torch|c10|ATen|caffe2)(?:/|\.h$)|^torch\.h$")),
    ("ggml", _rx(r"^(?:ggml|gguf)(?:[-_/.]|$)|^(?:whisper|llama)\.h$")),
    ("ort", _rx(r"^(?:onnxruntime|onnx)/|^onnxruntime_[^/]*\.h$")),
    ("protobuf", _rx(r"\.pb\.h$|^google/protobuf/|^protobuf/")),
    ("ctranslate2", _rx(r"^ctranslate2/")),
    ("cuda", _rx(r"^(?:cuda|CUDA)(?:/|\.h$|_runtime|_runtime_api|_fp16|_bf16|_functors)|^(?:cublas|cudnn|cufft|curand|nvrtc|nvml|nvToolsExt|thrust|cub)(?:/|\.h$|_)|^cooperative_groups")),
    ("boost", _rx(r"^boost/")),
    ("other-sdk", _rx(r"^(?:yaml-cpp/|yaml\.h$|YAML/|soxr\.h$|sherpa/|sherpa-onnx|portaudio\.h$|libav|libsw|libavcodec/|libavformat/|libavutil/|ffmpeg/|fmt/|spdlog/|nlohmann/|pybind11/|re2/|absl/|openssl/|curl/|zlib\.h$)")),
]


def classify_include(root: Path, rel_file: str, header: str):
    h = header.replace("\\", "/")
    resolved = None
    if not h.startswith("/") and not h.startswith("backend/"):
        cand = (root / rel_file).parent.joinpath(h)
        try:
            resolved = cand.resolve().relative_to(root.resolve()).as_posix()
        except (OSError, ValueError):
            resolved = None
    for fam, rx in HDR_FAMILY_RULES:
        if fam == "backend-private":
            if rx.search(h) or (resolved and resolved.startswith("code/backend/inference/backends/")):
                return fam
            continue
        if rx.search(h):
            return fam
    return None


# ---- CMake target 图 ----
@dataclass
class TargetInfo:
    defined_in: str
    kind: str


@dataclass
class Context:
    root: Path
    module_origin: dict = field(default_factory=dict)
    targets: dict = field(default_factory=dict)
    aliases: dict = field(default_factory=dict)

    def resolve_alias(self, name: str) -> str:
        seen = set()
        while name in self.aliases and name not in seen:
            seen.add(name)
            name = self.aliases[name]
        return name

    def layer_of_target(self, name: str):
        resolved = self.resolve_alias(name)
        info = self.targets.get(resolved)
        if not info:
            return None, None
        f = info.defined_in
        if f.startswith(BACKEND_PREFIX):
            return resolved, f[len(BACKEND_PREFIX):]
        return resolved, f

    def layer_of_module(self, name: str):
        origin = self.module_origin.get(name)
        if not origin:
            return None, None
        if origin.startswith(BACKEND_PREFIX):
            return origin, origin[len(BACKEND_PREFIX):]
        return origin, origin


def build_context(root: Path) -> Context:
    ctx = Context(root=root)
    backend = root / "code" / "backend"
    # 模块声明来源：优先 export module 的 .ixx；实现单元 .cpp 也可声明模块名。
    candidates = defaultdict(list)
    for p in iter_files(root, "code/backend", SOURCE_SUFFIXES):
        rel = rel_posix(root, p)
        clean = strip_cpp(read_text(p), keep_strings=False)
        for m in MODULE_DECL_RE.finditer(clean):
            exported = bool(m.group(1))
            name = m.group(2)
            # 排除 module; 与分区名（正则已排除冒号）；模块名必须含点或已知项目名
            if "." not in name and name not in ("gsv", "tvlib"):
                # rvc.train 等含点；gsv/tvlib 单名模块；其他单名单名也允许登记
                pass
            candidates[name].append((0 if (exported and p.suffix == ".ixx") else (1 if exported else 2), rel))
    for name, items in candidates.items():
        items.sort()
        ctx.module_origin[name] = items[0][1]
    # CMake target 定义/别名
    for p in iter_files(root, "code/backend", CMAKE_SUFFIXES):
        rel = rel_posix(root, p)
        for call in parse_cmake_calls(read_text(p)):
            cname = call["name"]
            if cname in ("add_library", "add_executable"):
                if not call["args"]:
                    continue
                tgt = call["args"][0][0]
                if "$" in tgt:
                    continue
                if len(call["args"]) >= 2 and call["args"][1][0] == "ALIAS":
                    if len(call["args"]) >= 3:
                        ctx.aliases[tgt] = call["args"][2][0]
                else:
                    ctx.targets.setdefault(tgt, TargetInfo(rel, cname))
            elif cname in ("voc_library", "voc_model_modules"):
                if call["args"]:
                    tgt = call["args"][0][0]
                    if "$" not in tgt:
                        ctx.targets.setdefault(tgt, TargetInfo(rel, cname))
            elif cname == "voc_device_library":
                if call["args"]:
                    tgt = call["args"][0][0]
                    if "$" not in tgt:
                        for t in (tgt, tgt + "_cpu", tgt + "_cuda"):
                            ctx.targets.setdefault(t, TargetInfo(rel, cname))
    return ctx


@dataclass
class Violation:
    rule: str
    file: str
    line: int
    fields: dict
    summary: str
    lines: list = field(default_factory=list)
    snippets: list = field(default_factory=list)


def make_counted_violations(rule: str, hits):
    """hits: [(file, line, family, token, snippet)] -> 每 (file,family,token) 一条计数组违规。"""
    groups = defaultdict(list)
    for file, line, family, token, snippet in hits:
        groups[(file, family, token)].append((line, snippet))
    out = []
    for (file, family, token), occ in sorted(groups.items()):
        occ.sort(key=lambda x: x[0])
        lines = sorted(set(x[0] for x in occ))
        snippets = []
        seen = set()
        for ln, sn in occ:
            if sn not in seen:
                seen.add(sn)
                snippets.append((ln, sn))
        fields = {"file": file, "family": family, "token": token, "count": len(occ)}
        out.append(Violation(rule, file, occ[0][0], fields, "[" + family + "] " + token + " x" + str(len(occ)), lines, snippets))
    return out


# ---- 规则扫描 ----
def scan_workflow_sources(root: Path, ctx: Context):
    out = []
    for p in iter_files(root, "code/backend/workflows", SOURCE_SUFFIXES):
        rel = rel_posix(root, p)
        for line, mode, name in parse_imports(read_text(p)):
            origin = ctx.module_origin.get(name)
            layer = origin[len(BACKEND_PREFIX):] if origin and origin.startswith(BACKEND_PREFIX) else None
            allowed = False
            if name in WORKFLOW_ALLOWED_SHARED_MODULES:
                allowed = True
            elif layer is not None and layer.startswith(WORKFLOW_SOURCE_ALLOWED_LAYERS):
                allowed = True
            elif layer is not None and (layer.startswith("inference/service/inference/") or layer.startswith("inference/service/training/")):
                allowed = name in WORKFLOW_ALLOWED_SERVICE_MODULES
            elif name in WORKFLOW_ALLOWED_SERVICE_MODULES:
                allowed = True
            if allowed:
                continue
            detail = "来源 " + (layer if layer else "未解析模块（按实现层未知处理）")
            fields = {"file": rel, "mode": mode, "module": name}
            prefix = "export import " if mode == "export" else "import "
            out.append(Violation("ARCH-WF-SRC", rel, line, fields, (prefix + name + " <- " + detail)))
    return out


SCOPE_WORDS = {"PUBLIC", "PRIVATE", "INTERFACE", "LINK_PUBLIC", "LINK_PRIVATE", "LINK_INTERFACE_LIBRARIES"}


def expand_link_dep(token: str):
    """把一个 target_link_libraries 参数展开为候选依赖名；系统关键字/无法解析的表达式返回空。"""
    if not token or token in SCOPE_WORDS or token in ("debug", "optimized", "general"):
        return []
    if token.startswith("-"):
        return []
    if token.startswith("$<"):
        m = re.match(r"^\$<(?:LINK_ONLY|LINK_LIBRARY|BUILD_INTERFACE|BUILD_LOCAL_INTERFACE|INSTALL_INTERFACE):(.+)>$", token)
        if m:
            out = []
            for x in re.split(r"[;,]", m.group(1)):
                x = x.strip()
                if x:
                    out.extend(expand_link_dep(x))
            return out
        # 复杂生成式（如嵌套条件）：保守提取其中的项目 target 名，避免漏检 $<...:voc_xxx> 形式的反向链接。
        return re.findall(r"(?<![A-Za-z0-9_])(?:voc_[A-Za-z0-9_]+|tvlib(?:_modules)?|rvc(?:::[A-Za-z0-9_]+)?|gsv_[A-Za-z0-9_]+)(?![A-Za-z0-9_])", token)
    if token.startswith("$"):
        return []
    return [token]


def parse_link_calls(root: Path, subdir: str):
    """返回 [(rel_file, target, scope, dep, line)]；只处理仓库内直接字面 target 形式。"""
    out = []
    for p in iter_files(root, subdir, CMAKE_SUFFIXES):
        rel = rel_posix(root, p)
        for call in parse_cmake_calls(read_text(p)):
            if call["name"] != "target_link_libraries":
                continue
            args = call["args"]
            if not args:
                continue
            target = args[0][0]
            scope = "DEFAULT"
            for tok, line in args[1:]:
                if tok in ("PUBLIC", "PRIVATE", "INTERFACE"):
                    scope = tok
                    continue
                if tok == "LINK_PUBLIC":
                    scope = "PUBLIC"
                    continue
                if tok == "LINK_PRIVATE":
                    scope = "PRIVATE"
                    continue
                if tok in ("LINK_INTERFACE_LIBRARIES", "debug", "optimized", "general"):
                    continue
                for dep in expand_link_dep(tok):
                    out.append((rel, target, scope, dep, line))
    return out


def scan_workflow_links(root: Path, ctx: Context):
    out = []
    for rel, target, scope, dep, line in parse_link_calls(root, "code/backend/workflows"):
        resolved, layer = ctx.layer_of_target(dep)
        if layer is None:
            # 未定义的 project 命名按实现层缺省处理；系统库（winhttp/bcrypt 等）不在此列。
            if re.match(r"^(?:voc_[A-Za-z0-9_]+|tvlib(?:_modules)?|rvc(?:::[A-Za-z0-9_]+)?|gsv_[A-Za-z0-9_]+)$", dep):
                layer = "未解析的 project target（按实现层缺省处理）"
            else:
                continue
        elif layer.startswith(WORKFLOW_ALLOWED_LAYERS) or resolved in WORKFLOW_ALLOWED_CONTRACT_TARGETS:
            continue
        fields = {"file": rel, "target": target, "scope": scope, "dependency": dep}
        summary = "target=" + target + " " + scope + " -> " + dep + "（定义于 code/backend/" + layer + "）"
        out.append(Violation("ARCH-WF-LINK", rel, line, fields, summary))
    return out


def scan_service(root: Path, ctx: Context):
    incs = []
    type_hits = []
    for p in iter_files(root, "code/backend/inference/service", SOURCE_SUFFIXES):
        rel = rel_posix(root, p)
        raw = read_text(p)
        keep = strip_cpp(raw, keep_strings=True)
        for m in INCLUDE_RE.finditer(keep):
            line = keep.count("\n", 0, m.start()) + 1
            header = m.group(1)
            fam = classify_include(root, rel, header)
            if fam:
                incs.append(Violation("ARCH-SVC-INCLUDE", rel, line, {"file": rel, "family": fam, "header": header}, "#include " + header + "（" + fam + "）"))
        clean = strip_cpp(raw, keep_strings=False)
        off = 0
        for ln, textline in enumerate(clean.splitlines(True), 1):
            stripped = textline.strip()
            skip = False
            if not stripped or stripped.startswith("#"):
                skip = True
            elif re.match(r"^(?:export\s+)?import\b|^(?:export\s+)?module\b", stripped):
                skip = True
            if not skip:
                for fam, rx in SERVICE_TYPE_PATTERNS:
                    for m in rx.finditer(textline):
                        token = m.group(0)
                        if fam == "ggml" and token == "ggml_files":
                            continue
                        if fam == "gguf" and token == "gguf_files":
                            continue
                        type_hits.append((rel, ln, fam, token, textline.strip()[:170]))
            off += len(textline)
    return incs, make_counted_violations("ARCH-SVC-TYPE", type_hits)


def scan_training_links(root: Path, ctx: Context):
    out = []
    for rel, target, scope, dep, line in parse_link_calls(root, "code/backend/training"):
        resolved, layer = ctx.layer_of_target(dep)
        why = None
        if layer is not None:
            if layer.startswith(("training/", "compute/", "foundation/", "tasks/", "audio/")):
                continue
            if layer.startswith("inference/"):
                why = "具体计算/后端实现 target（定义于 code/backend/" + layer + "）"
            elif layer.startswith("models/"):
                if resolved in TRAIN_ALLOWED_MODEL_CONTRACTS:
                    continue
                why = "具体模型实现 target（定义于 code/backend/" + layer + "）"
            else:
                continue
        elif re.match(r"^(?:voc_torch(?:_headers|_script|_cuda)?|rvc|rvc::engine|gsv_engine)$", dep):
            why = "直接链接 Torch/RVC 具体计算库"
        else:
            continue
        fields = {"file": rel, "target": target, "scope": scope, "dependency": dep}
        summary = "target=" + target + " " + scope + " -> " + dep + "（" + why + "）"
        out.append(Violation("ARCH-TRAIN-LINK", rel, line, fields, summary))
    return out


def scan_torch_generic(root: Path):
    subdir = "code/backend/inference/backends/torch"
    families = {p.name for p in (root / "code/backend/models/torch").iterdir() if p.is_dir()}
    # 下划线也作为分隔符，覆盖 voc_rvc_api、rvc::engine 等命名。
    names = "|".join(re.escape(name) for name in sorted(families))
    forbidden = re.compile(r"(?<![a-z0-9])(" + names + r"|models|inference[./]service)(?![a-z0-9])", re.I)
    for p in iter_files(root, subdir, SOURCE_SUFFIXES + CMAKE_SUFFIXES):
        rel = rel_posix(root, p)
        raw = read_text(p)
        if p.name in CMAKE_SUFFIXES or p.suffix == ".cmake":
            lines = strip_cmake_comments(raw).splitlines()
        else:
            lines = strip_cpp(raw, keep_strings=False).splitlines()
            for i, line in enumerate(strip_cpp(raw, keep_strings=True).splitlines()):
                if header := INCLUDE_RE.match(line):
                    lines[i] = header[1]
        seen = set()
        for line, value in enumerate([p.relative_to(root / subdir).as_posix(), *lines]):
            for match in forbidden.finditer(value):
                token = match[0].lower()
                if token in seen:
                    continue
                seen.add(token)
                fields = {"file": rel, "token": token}
                yield Violation("ARCH-TORCH-GENERIC", rel, max(1, line), fields, value.strip())


# 现有的训练执行端口和纯策略。新增训练业务模块/目标默认不对模型层开放。
MODEL_TRAIN_MODULES = {
    "gsv.training.api", "gsv.training.backend", "gsv.training.gpt", "gsv.training.sovits",
    "gsv.training.prefetch", "voc.training.conversion.rvc.backend", "voc.training.rvc.checkpoint_plan",
}
MODEL_TRAIN_TARGETS = {"voc_gsv_training_api", "voc_rvc_training_api", "voc_training_policy"}


def scan_model_reverse(root: Path, ctx: Context):
    imports = []
    links = []
    for p in iter_files(root, "code/backend/models", SOURCE_SUFFIXES):
        rel = rel_posix(root, p)
        for line, mode, name in parse_imports(read_text(p)):
            _, layer = ctx.layer_of_module(name)
            training_impl = layer and layer.startswith("training/") and name not in MODEL_TRAIN_MODULES
            if (training_impl or name in ("voc.inference.service", "voc.workflows")
                    or name.startswith(("voc.inference.service.", "voc.workflows."))):
                fields = {"file": rel, "mode": mode, "module": name}
                prefix = "export import " if mode == "export" else "import "
                imports.append(Violation("ARCH-MODEL-IMPORT", rel, line, fields, prefix + name))
    for rel, target, scope, dep, line in parse_link_calls(root, "code/backend/models"):
        resolved, layer = ctx.layer_of_target(dep)
        hit = False
        why = ""
        if dep == "voc_gpu_runtime" or resolved == "voc_gpu_runtime":
            hit = True
            why = "voc_gpu_runtime（GPU 运行时实现）"
        elif layer is not None and layer.startswith("inference/service/"):
            hit = True
            why = "推理服务实现 target（定义于 code/backend/" + layer + "）"
        elif layer and layer.startswith("training/") and resolved not in MODEL_TRAIN_TARGETS:
            hit = True
            why = "训练业务实现 target（定义于 code/backend/" + layer + "）"
        if not hit:
            continue
        fields = {"file": rel, "target": target, "scope": scope, "dependency": dep}
        summary = "target=" + target + " " + scope + " -> " + dep + "（" + why + "）"
        links.append(Violation("ARCH-MODEL-LINK", rel, line, fields, summary))
    return imports, links


def scan_public_types(root: Path, ctx: Context):
    hits = []
    for p in iter_files(root, "code/backend", (".ixx",)):
        rel = rel_posix(root, p)
        raw = read_text(p)
        clean = strip_cpp(raw, keep_strings=False)
        # 只统计公共模块接口单元（export module）；非公开实现 .cpp 由其他规则负责。
        if not re.search(r"(?m)^[ \t]*export\s+module\s+[A-Za-z_][\w.]*\s*;", clean):
            continue
        for ln, textline in enumerate(clean.splitlines(), 1):
            stripped = textline.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if re.match(r"^(?:export\s+)?(?:import|module)\b", stripped):
                continue
            for fam, rx in PUBLIC_TYPE_PATTERNS:
                for m in rx.finditer(textline):
                    hits.append((rel, ln, fam, m.group(0), stripped[:170]))
    return make_counted_violations("ARCH-PUB-TYPE", hits)

GSV_CONTRACT_SUBDIR = "code/backend/compute/gsv/contracts"
TRAIN_BOOST_RE = re.compile(r"(?m)^[ \t]*#[ \t]*include[ \t]*[<\"](boost/[^>\"]+)[>\"]")
GSV_LAYER_MARKER_RE = re.compile(r"@layer[ \t]+([a-z][a-z0-9-]*)")
GSV_LAYER_NAMES = ("pure-contract", "service-api", "adapter-abi", "model-runtime")
# (所需层, 触发该层的声明模式)：声明了这些符号的文件必须在 @layer 标记里写明对应层次。
GSV_LAYER_REQUIREMENTS = (
    ("adapter-abi", _rx(r"\b(?:gsv_gpu_[A-Za-z0-9_]+|gsv_ctc_[A-Za-z0-9_]+|GsvGpu[A-Za-z0-9_]*)\b")),
    ("service-api", _rx(r"\bclass[ \t]+(?:Engine|Runner)\b|\bvoc::(?:file_identity|model_files)\b")),
)


def scan_training_boost(root: Path, ctx: Context):
    """ARCH-TRAIN-BOOST：training 目录源码不得直接 include Boost 头（R19 清单编解码器分层）。"""
    out = []
    for p in iter_files(root, "code/backend/training", SOURCE_SUFFIXES):
        rel = rel_posix(root, p)
        clean = strip_cpp(read_text(p), keep_strings=True)
        for m in TRAIN_BOOST_RE.finditer(clean):
            line = clean.count("\n", 0, m.start()) + 1
            header = m.group(1)
            fields = {"file": rel, "header": header}
            out.append(Violation("ARCH-TRAIN-BOOST", rel, line, fields,
                                 "#include <" + header + ">（training 层不得直接依赖 Boost）"))
    return out


def scan_gsv_contract_layers(root: Path, ctx: Context):
    """ARCH-GSV-LAYER：compute/gsv/contracts 的模块单元必须用 @layer 声明层次并与声明内容一致。"""
    out = []
    for p in iter_files(root, GSV_CONTRACT_SUBDIR, (".ixx",)):
        rel = rel_posix(root, p)
        raw = read_text(p)
        clean = strip_cpp(raw, keep_strings=False)
        declared = set(GSV_LAYER_MARKER_RE.findall(raw))
        fields = {"file": rel, "layer": "missing"}
        if not declared:
            out.append(Violation("ARCH-GSV-LAYER", rel, 1, fields,
                                 "模块单元未声明 @layer（" + "/".join(GSV_LAYER_NAMES) + "）"))
            continue
        for layer, rx in GSV_LAYER_REQUIREMENTS:
            if layer in declared:
                continue
            match = rx.search(clean)
            if match is None:
                continue
            line = clean.count("\n", 0, match.start()) + 1
            out.append(Violation("ARCH-GSV-LAYER", rel, line, {"file": rel, "layer": layer},
                                 "声明了 " + layer + " 层符号（" + match.group(0) + "）但文件未标记 @layer " + layer))
    return out


def scan_repository(root: Path):
    ctx = build_context(root)
    violations = []
    violations.extend(scan_workflow_sources(root, ctx))
    violations.extend(scan_workflow_links(root, ctx))
    incs, svc_types = scan_service(root, ctx)
    violations.extend(incs)
    violations.extend(svc_types)
    violations.extend(scan_training_links(root, ctx))
    violations.extend(scan_torch_generic(root))
    model_imports, model_links = scan_model_reverse(root, ctx)
    violations.extend(model_imports)
    violations.extend(model_links)
    violations.extend(scan_public_types(root, ctx))
    violations.extend(scan_training_boost(root, ctx))
    violations.extend(scan_gsv_contract_layers(root, ctx))
    return violations, ctx


# ---- baseline 读写/匹配 ----
BEGIN_MARKER = "# === BEGIN ARCHITECTURE BASELINE ==="
END_MARKER = "# === END ARCHITECTURE BASELINE ==="


def key_of(rule: str, fields: dict):
    return tuple(fields[f] for f in RULES[rule]["fields"])


def baseline_entry_for(v: Violation, existing_reason=None):
    rule = v.rule
    entry = {}
    for f in RULES[rule]["fields"]:
        entry[f] = v.fields[f]
    if RULES[rule].get("counted"):
        entry["count"] = v.fields["count"]
    override = None
    if rule == "ARCH-MODEL-LINK":
        override = REASON_OVERRIDES.get((rule, v.fields["file"], v.fields["target"], v.fields["dependency"]))
    elif rule == "ARCH-MODEL-IMPORT":
        override = REASON_OVERRIDES.get((rule, v.fields["file"], v.fields["mode"], v.fields["module"]))
    if override:
        entry["reason"] = override
    elif existing_reason:
        entry["reason"] = existing_reason
    return entry


def format_baseline_json(rules_entries: dict) -> str:
    ordered_entries = {}
    for rule in RULE_ORDER:
        entries = rules_entries.get(rule, [])
        if entries:
            ordered_entries[rule] = sorted(entries, key=lambda e: tuple(str(e.get(f, "")) for f in RULES[rule]["fields"]))
    lines = ["{", '  "schema": 1,', '  "rules": {']
    rule_names = [r for r in RULE_ORDER if r in ordered_entries]
    for ri, rule in enumerate(rule_names):
        lines.append("    " + json.dumps(rule) + ": [")
        entries = ordered_entries[rule]
        for ei, entry in enumerate(entries):
            # 保证字段顺序：fields -> count -> reason
            ordered = {}
            for f in RULES[rule]["fields"]:
                ordered[f] = entry[f]
            if "count" in entry:
                ordered["count"] = entry["count"]
            if entry.get("reason"):
                ordered["reason"] = entry["reason"]
            lines.append("      " + json.dumps(ordered, ensure_ascii=False) + ("," if ei < len(entries) - 1 else ""))
        lines.append("    ]" + ("," if ri < len(rule_names) - 1 else ""))
    lines.extend(["  }", "}"])
    return "\n".join(lines)


def load_baseline():
    try:
        data = json.loads(BASELINE_JSON)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("内嵌 BASELINE_JSON 无法解析: " + str(exc))
    out = {}
    for rule in RULE_ORDER:
        out[rule] = {}
        for entry in data.get("rules", {}).get(rule, []):
            key = tuple(entry[f] for f in RULES[rule]["fields"])
            out[rule][key] = entry
    return out


def build_baseline_entries(violations, existing=None):
    existing = existing or {}
    by_rule = defaultdict(list)
    for v in violations:
        key = key_of(v.rule, v.fields)
        old = existing.get(v.rule, {}).get(key)
        old_reason = old.get("reason") if old else None
        by_rule[v.rule].append(baseline_entry_for(v, old_reason))
    return by_rule


def replace_baseline_in_script(script_path: Path, baseline_text: str):
    text = read_text(script_path)
    # 只匹配独立成行的真实区块标记，避免命中上方 BEGIN_MARKER/END_MARKER 字符串常量定义。
    begin = text.find("\n" + BEGIN_MARKER + "\n")
    end = text.find("\n" + END_MARKER + "\n")
    if begin < 0 or end < 0 or end <= begin:
        raise RuntimeError("脚本内未找到独立的 BASELINE 标记行")
    new_block = BEGIN_MARKER + '\nBASELINE_JSON = r"""\n' + baseline_text + '\n"""\n' + END_MARKER
    new_text = text[:begin + 1] + new_block + text[end + 1 + len(END_MARKER):]
    script_path.write_text(new_text, encoding="utf-8", newline="\n")


def describe_entry(rule: str, entry: dict):
    fields = RULES[rule]["fields"]
    if rule in ("ARCH-WF-SRC", "ARCH-MODEL-IMPORT"):
        prefix = "export import " if entry["mode"] == "export" else "import "
        return entry["file"] + "  " + prefix + entry["module"]
    if rule in ("ARCH-WF-LINK", "ARCH-TRAIN-LINK", "ARCH-MODEL-LINK"):
        return entry["file"] + "  target=" + entry["target"] + " " + entry["scope"] + " -> " + entry["dependency"]
    if rule == "ARCH-SVC-INCLUDE":
        return entry["file"] + "  #include " + entry["header"] + "（" + entry["family"] + "）"
    if rule in ("ARCH-SVC-TYPE", "ARCH-PUB-TYPE"):
        return entry["file"] + "  [" + entry["family"] + "] " + entry["token"] + " x" + str(entry.get("count", 1))
    return entry["file"] + "  " + " ".join(str(entry.get(f, "")) for f in fields)


def check(root: Path, baseline: dict):
    violations, ctx = scan_repository(root)
    current_by_key = {}
    for v in violations:
        key = key_of(v.rule, v.fields)
        current_by_key[(v.rule, key)] = v
    matched = []
    new_groups = []
    stale = []
    for rule in RULE_ORDER:
        counted = RULES[rule].get("counted", False)
        for key, v in sorted(current_by_key.items()):
            if key[0] != rule:
                continue
            entry = baseline.get(rule, {}).get(key[1])
            if entry is None:
                new_groups.append((v, None))
                continue
            if counted:
                allowed = int(entry.get("count", 0))
                actual = int(v.fields["count"])
                if actual > allowed:
                    new_groups.append((v, allowed))
                elif actual < allowed:
                    stale.append((rule, entry, v, actual, allowed))
                    matched.append((rule, entry, v))
                else:
                    matched.append((rule, entry, v))
            else:
                matched.append((rule, entry, v))
        for key, entry in baseline.get(rule, {}).items():
            if (rule, key) not in current_by_key:
                stale.append((rule, entry, None, 0, 1))
    return violations, matched, new_groups, stale


def occurrences_of(v: Violation) -> int:
    return int(v.fields.get("count", 1))


def print_report(root: Path, violations, matched, new_groups, stale, baseline: dict):
    baseline_entries_total = sum(len(v) for v in baseline.values())
    baseline_occ_total = 0
    for rule in RULE_ORDER:
        counted = RULES[rule].get("counted", False)
        for entry in baseline.get(rule, {}).values():
            baseline_occ_total += int(entry.get("count", 1)) if counted else 1
    current_occ = sum(occurrences_of(v) for v in violations)
    new_occ = 0
    for v, allowed in new_groups:
        if allowed is None:
            new_occ += occurrences_of(v)
        else:
            new_occ += max(0, occurrences_of(v) - allowed)
    matched_occ = 0
    for rule, entry, v in matched:
        if RULES[rule].get("counted"):
            matched_occ += min(int(v.fields["count"]), int(entry.get("count", 0)))
        else:
            matched_occ += 1
    stale_occ = baseline_occ_total - matched_occ
    print("mkvoc architecture static gate (read-only)")
    print("root: " + str(root))
    print("rules: " + str(len(RULE_ORDER)) + " (all enforced; baseline only records existing debt per rule)")
    for idx, rule in enumerate(RULE_ORDER, 1):
        spec = RULES[rule]
        print("  " + str(idx) + ". " + rule + " — " + spec["title"])
        print("     rationale: " + spec["why"])
    print("explicit allowlist / contract definitions (not baseline debt):")
    print("  workflows allowed layers for sources: " + ", ".join(WORKFLOW_SOURCE_ALLOWED_LAYERS))
    print("  workflows allowed layers for CMake links: " + ", ".join(WORKFLOW_ALLOWED_LAYERS))
    for t, why in sorted(WORKFLOW_ALLOWED_CONTRACT_TARGETS.items()):
        print("  workflow contract target " + t + ": " + why)
    for m, why in sorted(WORKFLOW_ALLOWED_SHARED_MODULES.items()):
        print("  workflow shared type module " + m + ": " + why)
    for m in sorted(WORKFLOW_ALLOWED_SERVICE_MODULES):
        print("  workflow allowed service API " + m)
    for t, why in sorted(TRAIN_ALLOWED_MODEL_CONTRACTS.items()):
        print("  training allowed model contract " + t + ": " + why)
    print("  service/platform boundary: Windows/DXGI/WRL APIs are not counted as third-party inference SDK types")
    print("  compute/gsv/contracts layers (@layer): " + "/".join(GSV_LAYER_NAMES) + "（ARCH-GSV-LAYER）")
    print("  training 层第三方序列化：Boost 头由 ARCH-TRAIN-BOOST 拒绝；清单编解码器属于适配目标 voc_rvc_manifest")
    print()
    print("statistics:")
    print("  baseline entries: " + str(baseline_entries_total) + " (covered occurrences: " + str(baseline_occ_total) + ")")
    print("  current violations: " + str(current_occ) + " occurrences; matched baseline occurrences: " + str(matched_occ))
    print("  new/unregistered: " + str(len(new_groups)) + " groups, " + str(new_occ) + " occurrences")
    print("  stale/removable baseline: " + str(len(stale)) + " entries (" + str(max(0, stale_occ)) + " occurrences no longer present)")
    print("  per rule: baseline_entries | baseline_occ | current_occ | new_occ | stale_entries")
    for rule in RULE_ORDER:
        b_entries = len(baseline.get(rule, {}))
        b_occ = sum((int(e.get("count", 1)) if RULES[rule].get("counted") else 1) for e in baseline.get(rule, {}).values())
        c_occ = sum(occurrences_of(v) for v in violations if v.rule == rule)
        n_occ = 0
        for v, allowed in new_groups:
            if v.rule != rule:
                continue
            n_occ += occurrences_of(v) if allowed is None else max(0, occurrences_of(v) - allowed)
        s_entries = sum(1 for r, e, v, a, al in stale if r == rule)
        print("    " + rule.ljust(20) + str(b_entries).rjust(4) + " | " + str(b_occ).rjust(4) + " | " + str(c_occ).rjust(4) + " | " + str(n_occ).rjust(3) + " | " + str(s_entries).rjust(3))
    print()
    # baseline items (matched + stale)
    by_rule_current = defaultdict(list)
    for rule, entry, v in matched:
        by_rule_current[rule].append((entry, v))
    print("BASELINE items (registered existing debt; matched against current tree):")
    for rule in RULE_ORDER:
        items = by_rule_current.get(rule, [])
        if not items:
            continue
        print("[" + rule + "] " + str(len(items)) + " entries")
        for entry, v in sorted(items, key=lambda x: (x[0]["file"], describe_entry(rule, x[0]))):
            counted = RULES[rule].get("counted", False)
            extra = ""
            if counted:
                lns = ",".join(str(x) for x in v.lines)
                extra = " lines=" + lns
            print("  " + describe_entry(rule, entry) + extra)
            if entry.get("reason"):
                print("      reason: " + entry["reason"])
    if stale:
        print("STALE baseline entries (no longer present or count decreased; run --update-baseline to shrink):")
        for rule, entry, v, actual, allowed in stale:
            if v is None:
                print("  [" + rule + "] " + describe_entry(rule, entry) + " (absent)")
            else:
                print("  [" + rule + "] " + describe_entry(rule, entry) + " (baseline count " + str(allowed) + ", current " + str(actual) + ")")
    print()
    print("NEW / UNREGISTERED violations:")
    if not new_groups:
        print("  (none)")
    else:
        for v, allowed in sorted(new_groups, key=lambda x: (RULE_ORDER.index(x[0].rule), x[0].file, x[0].line)):
            if allowed is None:
                print("  [" + v.rule + "] " + v.file + ":" + str(v.line) + "  " + v.summary)
            else:
                print("  [" + v.rule + "] " + v.file + ":" + str(v.line) + "  " + v.summary + "  (baseline count " + str(allowed) + ", current " + str(v.fields["count"]) + "; lines=" + ",".join(str(x) for x in v.lines) + ")")
            for ln, sn in v.snippets[:6]:
                print("      line " + str(ln) + ": " + sn)
            if len(v.snippets) > 6:
                print("      ... (" + str(len(v.snippets) - 6) + " more distinct lines)")
    print()
    if new_groups:
        print("result: FAIL — " + str(len(new_groups)) + " new/unregistered violation group(s), " + str(new_occ) + " occurrence(s).")
    else:
        print("result: PASS — no new/unregistered violations (stale baseline entries: " + str(len(stale)) + ").")
    return len(new_groups) == 0


# ---- 自检：仅在系统临时目录复制并修改副本，绝不改真实仓库文件 ----
def self_test():
    real_root = DEFAULT_ROOT
    real_script = SCRIPT_PATH
    print("self-test: source root = " + str(real_root))
    print("self-test: copying code/backend and check_architecture.py into a temporary directory (real files are never modified)")
    failures = []
    with tempfile.TemporaryDirectory(prefix="mkvoc-arch-gate-") as td:
        tmp = Path(td)
        shutil.copytree(real_root / "code" / "backend", tmp / "code" / "backend")
        (tmp / "code" / "tools").mkdir(parents=True, exist_ok=True)
        temp_script = tmp / "code" / "tools" / "check_architecture.py"
        shutil.copy2(real_script, temp_script)

        def run(*args):
            return subprocess.run([sys.executable, str(temp_script), *args], cwd=str(tmp), capture_output=True, text=True, encoding="utf-8", errors="replace")

        def check_step(label, ok, detail=""):
            print("  [" + ("PASS" if ok else "FAIL") + "] " + label + ((" — " + detail) if detail else ""))
            if not ok:
                failures.append(label)

        # 1. 以当前临时副本刷新临时脚本内的 baseline，然后默认检查必须退出 0。
        r = run("--update-baseline")
        check_step("temp --update-baseline exits 0", r.returncode == 0, "rc=" + str(r.returncode))
        r = run()
        check_step("clean temp tree default check exits 0", r.returncode == 0 and "result: PASS" in r.stdout, "rc=" + str(r.returncode))
        if r.returncode != 0:
            print(r.stdout[-3000:])
            print(r.stderr[-2000:])

        # 1b. 计数棘轮：在已登记的文件/令牌上再增加一次使用（不改文件结构）也必须失败。
        emitted = run("--emit-baseline")
        try:
            emitted_rules = json.loads(emitted.stdout)["rules"] if emitted.returncode == 0 else {}
        except Exception:  # noqa: BLE001
            emitted_rules = {}
        counted_entry = None
        counted_rule = None
        for rule in ("ARCH-SVC-TYPE", "ARCH-PUB-TYPE"):
            if emitted_rules.get(rule):
                counted_entry = emitted_rules[rule][0]
                counted_rule = rule
                break
        if counted_entry is not None:
            target_file = tmp / counted_entry["file"]
            original_text = read_text(target_file)
            try:
                with target_file.open("a", encoding="utf-8", newline="\n") as f:
                    f.write("\n" + counted_entry["token"] + " selftest_extra_occurrence;\n")
                r = run()
                check_step("existing token count increment is rejected (" + counted_rule + " " + counted_entry["token"] + ")",
                           r.returncode == 1 and "baseline count" in r.stdout and counted_rule in r.stdout,
                           "rc=" + str(r.returncode))
            finally:
                target_file.write_text(original_text, encoding="utf-8", newline="\n")
        else:
            check_step("existing token count increment is rejected", False, "no counted baseline entry available in temp tree")

        # 2. 只在临时副本注入最小合成违规（覆盖全部规则）。
        wf_src = tmp / "code/backend/workflows/settings/config.cpp"
        with wf_src.open("a", encoding="utf-8", newline="\n") as f:
            f.write("\nimport tvlib.runtime;\n")
        wf_cmake = tmp / "code/backend/workflows/settings/CMakeLists.txt"
        with wf_cmake.open("a", encoding="utf-8", newline="\n") as f:
            f.write("\ntarget_link_libraries(voc_settings PUBLIC tvlib_modules)\n")
        svc_bad = tmp / "code/backend/inference/service/inference/longcat/selftest_violation.cpp"
        svc_bad.write_text('#include <torch/types.h>\n\ntorch::Tensor selftest_tensor;\n', encoding="utf-8", newline="\n")
        train_cmake = tmp / "code/backend/training/CMakeLists.txt"
        with train_cmake.open("a", encoding="utf-8", newline="\n") as f:
            f.write("\ntarget_link_libraries(gsv_training PRIVATE rvc_train)\n")
        model_bad = tmp / "code/backend/models/torch/selftest_reverse.cpp"
        model_bad.write_text("import voc.workflows;\nimport voc.inference.service.runtime;\nimport gsv.training;\n", encoding="utf-8", newline="\n")
        torch_bad = tmp / "code/backend/inference/backends/torch/selftest.cpp"
        torch_bad.write_text("namespace rvc::train {}\nimport voc.models.torch.gsv;\n", encoding="utf-8")
        rvc_cmake = tmp / "code/backend/models/torch/rvc/common/CMakeLists.txt"
        with rvc_cmake.open("a", encoding="utf-8", newline="\n") as f:
            f.write("\ntarget_link_libraries(rvc PRIVATE voc_gpu_runtime gsv_training)\n")
        imports, links = scan_model_reverse(tmp, build_context(tmp))
        check_step("models cannot import training orchestration",
                   any(v.fields["module"] == "gsv.training" for v in imports))
        check_step("models cannot link training orchestration",
                   any(v.fields["dependency"] == "gsv_training" for v in links))
        pub_bad = tmp / "code/backend/models/torch/rvc/selftest_public.ixx"
        pub_bad.write_text("export module voc.models.selftest_public;\nimport std;\n\nexport extern \"C++\" {\ntorch::Tensor selftest_api();\n}\n", encoding="utf-8", newline="\n")
        # ARCH-TRAIN-BOOST：在临时 training 源码里直接 include Boost。
        train_boost_bad = tmp / "code/backend/training/common/schedule.cpp"
        with train_boost_bad.open("a", encoding="utf-8", newline="\n") as f:
            f.write("\n#include <boost/json.hpp>\n")
        # ARCH-GSV-LAYER：纯契约模块单元里塞入插件 C ABI 声明（未声明 @layer adapter-abi）。
        gsv_layer_bad = tmp / "code/backend/compute/gsv/contracts/gsv_contracts.ixx"
        with gsv_layer_bad.open("a", encoding="utf-8", newline="\n") as f:
            f.write("\n// selftest: adapter ABI declared in a pure-contract module unit\nextern \"C\" int gsv_gpu_selftest_layer();\n")

        r = run()
        out = r.stdout + "\n" + r.stderr
        check_step("injected temp tree exits nonzero (1)", r.returncode == 1, "rc=" + str(r.returncode))
        for rule in RULE_ORDER:
            check_step("detected synthetic " + rule, ("[" + rule + "]") in out and "NEW / UNREGISTERED" in out)
        check_step("new violations counted > 0", "new/unregistered: 0 groups" not in out)

        # 3. 显式刷新临时 baseline 后应恢复 0（证明 --update-baseline 只重写目标脚本内嵌块）。
        r2 = run("--update-baseline")
        check_step("temp --update-baseline after injection exits 0", r2.returncode == 0, "rc=" + str(r2.returncode))
        r3 = run()
        check_step("refreshed temp baseline default check exits 0", r3.returncode == 0 and "result: PASS" in r3.stdout, "rc=" + str(r3.returncode))
        # 确认真实脚本没有被自检改动：内容包含原始 baseline 标记且更新只发生在 temp_script。
        real_text = read_text(real_script)
        check_step("real script untouched marker present", BEGIN_MARKER in real_text and END_MARKER in real_text)
    if failures:
        print("self-test: FAIL — " + "; ".join(failures))
        return 1
    print("self-test: PASS — clean baseline=0; all synthetic violation classes detected (exit 1); temp baseline refresh works; real files untouched.")
    return 0


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description="mkvoc backend architecture static gate (read-only unless --update-baseline)")
    parser.add_argument("--root", default=None, help="repository root (default: two parents above this script)")
    parser.add_argument("--update-baseline", action="store_true", help="rewrite embedded baseline in this script from current tree")
    parser.add_argument("--emit-baseline", action="store_true", help="print baseline JSON for current tree to stdout without writing")
    parser.add_argument("--self-test", action="store_true", help="run synthetic violation checks in a temporary copy only")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    root = Path(args.root).resolve() if args.root else DEFAULT_ROOT
    if not (root / "code" / "backend").is_dir():
        print("error: not a mkvoc repository root (missing code/backend): " + str(root), file=sys.stderr)
        return 2
    try:
        baseline = load_baseline()
    except Exception as exc:  # noqa: BLE001
        print("error: " + str(exc), file=sys.stderr)
        return 2
    if args.update_baseline:
        violations, _ = scan_repository(root)
        by_rule = build_baseline_entries(violations, baseline)
        text = format_baseline_json(by_rule)
        replace_baseline_in_script(SCRIPT_PATH, text)
        total = sum(len(v) for v in by_rule.values())
        occ = sum(occurrences_of(v) for v in violations)
        print("baseline updated in " + str(SCRIPT_PATH) + ": " + str(total) + " entries covering " + str(occ) + " occurrences")
        for rule in RULE_ORDER:
            entries = by_rule.get(rule, [])
            print("  " + rule.ljust(20) + str(len(entries)).rjust(4) + " entries")
        return 0
    if args.emit_baseline:
        violations, _ = scan_repository(root)
        by_rule = build_baseline_entries(violations, baseline)
        print(format_baseline_json(by_rule))
        return 0
    violations, matched, new_groups, stale = check(root, baseline)
    ok = print_report(root, violations, matched, new_groups, stale, baseline)
    return 0 if ok else 1


# === BEGIN ARCHITECTURE BASELINE ===
BASELINE_JSON = r"""
{
  "schema": 1,
  "rules": {
    "ARCH-WF-LINK": [
      {"file": "code/backend/workflows/CMakeLists.txt", "target": "voc_application_api", "scope": "PUBLIC", "dependency": "voc_gsv_synthesis_session"},
      {"file": "code/backend/workflows/CMakeLists.txt", "target": "voc_application_api", "scope": "PUBLIC", "dependency": "voc_longcat_service"},
      {"file": "code/backend/workflows/CMakeLists.txt", "target": "voc_application_api", "scope": "PUBLIC", "dependency": "voc_training"},
      {"file": "code/backend/workflows/assets/CMakeLists.txt", "target": "voc_assets", "scope": "PRIVATE", "dependency": "voc_inference"},
      {"file": "code/backend/workflows/conversion/CMakeLists.txt", "target": "voc_conversion", "scope": "PUBLIC", "dependency": "voc_inference"},
      {"file": "code/backend/workflows/conversion/CMakeLists.txt", "target": "voc_conversion", "scope": "PUBLIC", "dependency": "voc_training"},
      {"file": "code/backend/workflows/enhancement/CMakeLists.txt", "target": "voc_enhancement", "scope": "PRIVATE", "dependency": "voc_inference"},
      {"file": "code/backend/workflows/synthesis/CMakeLists.txt", "target": "voc_synthesis", "scope": "PRIVATE", "dependency": "voc_training"},
      {"file": "code/backend/workflows/synthesis/CMakeLists.txt", "target": "voc_synthesis", "scope": "PUBLIC", "dependency": "voc_longcat_service"},
      {"file": "code/backend/workflows/transcription/CMakeLists.txt", "target": "voc_transcription", "scope": "PRIVATE", "dependency": "voc_inference"},
      {"file": "code/backend/workflows/transcription/CMakeLists.txt", "target": "voc_transcription", "scope": "PUBLIC", "dependency": "voc_inference"},
      {"file": "code/backend/workflows/workshop/CMakeLists.txt", "target": "voc_workshop", "scope": "PRIVATE", "dependency": "voc_inference"},
      {"file": "code/backend/workflows/workshop/CMakeLists.txt", "target": "voc_workshop", "scope": "PRIVATE", "dependency": "voc_training"},
      {"file": "code/backend/workflows/workshop/CMakeLists.txt", "target": "voc_workshop", "scope": "PUBLIC", "dependency": "voc_gsv_training_api"}
    ],
    "ARCH-PUB-TYPE": [
      {"file": "code/backend/audio/resample/tensor.ixx", "family": "torch", "token": "torch::Tensor", "count": 5},
      {"file": "code/backend/inference/backends/ggml/cpu_graph.ixx", "family": "ggml", "token": "ggml_backend_buffer", "count": 1},
      {"file": "code/backend/inference/backends/ggml/cpu_graph.ixx", "family": "ggml", "token": "ggml_backend_buffer_free", "count": 2},
      {"file": "code/backend/inference/backends/ggml/cpu_graph.ixx", "family": "ggml", "token": "ggml_backend_t", "count": 1},
      {"file": "code/backend/inference/backends/ggml/cpu_graph.ixx", "family": "ggml", "token": "ggml_context", "count": 4},
      {"file": "code/backend/inference/backends/ggml/cpu_graph.ixx", "family": "ggml", "token": "ggml_free", "count": 2},
      {"file": "code/backend/inference/backends/ggml/cpu_graph.ixx", "family": "ggml", "token": "ggml_tensor", "count": 11},
      {"file": "code/backend/inference/backends/ggml/cpu_graph.ixx", "family": "gguf", "token": "gguf_context", "count": 1},
      {"file": "code/backend/inference/backends/ggml/cpu_graph.ixx", "family": "gguf", "token": "gguf_free", "count": 2},
      {"file": "code/backend/models/torch/rvc/training/dataset/dataset.ixx", "family": "torch", "token": "torch::Device", "count": 1},
      {"file": "code/backend/models/torch/rvc/training/dataset/dataset.ixx", "family": "torch", "token": "torch::Tensor", "count": 16},
      {"file": "code/backend/models/torch/rvc/training/dataset/dataset.ixx", "family": "torch", "token": "torch::kCPU", "count": 1},
      {"file": "code/backend/models/torch/rvc/training/export/savee.ixx", "family": "torch", "token": "torch::Tensor", "count": 1},
      {"file": "code/backend/models/torch/rvc/training/features/features.ixx", "family": "torch", "token": "torch::Tensor", "count": 15},
      {"file": "code/backend/models/torch/rvc/training/trainer/checkpoint.ixx", "family": "torch", "token": "torch::Tensor", "count": 2},
      {"file": "code/backend/models/torch/rvc/training/trainer/checkpoint.ixx", "family": "torch", "token": "torch::optim::Optimizer", "count": 4},
      {"file": "code/backend/models/torch/rvc/training/trainer/networks.ixx", "family": "torch", "token": "torch::Device", "count": 11},
      {"file": "code/backend/models/torch/rvc/training/trainer/networks.ixx", "family": "torch", "token": "torch::Tensor", "count": 80},
      {"file": "code/backend/models/torch/rvc/training/trainer/trainer.ixx", "family": "torch", "token": "torch::Device", "count": 2},
      {"file": "code/backend/models/torch/rvc/training/trainer/trainer.ixx", "family": "torch", "token": "torch::kCPU", "count": 1},
      {"file": "code/backend/models/onnxruntime/rvc/dml_api.ixx", "family": "torch", "token": "torch::Device", "count": 1},
      {"file": "code/backend/models/onnxruntime/rvc/dml_api.ixx", "family": "torch", "token": "torch::Tensor", "count": 28},
      {"file": "code/backend/models/onnxruntime/rvc/native_graph.ixx", "family": "protobuf", "token": "native_onnx::Graph", "count": 1},
      {"file": "code/backend/models/onnxruntime/rvc/native_graph.ixx", "family": "protobuf", "token": "native_onnx::Model", "count": 1},
      {"file": "code/backend/models/onnxruntime/rvc/native_graph.ixx", "family": "protobuf", "token": "native_onnx::Node", "count": 1},
      {"file": "code/backend/models/onnxruntime/rvc/native_graph.ixx", "family": "protobuf", "token": "native_onnx::ValueInfo", "count": 2},
      {"file": "code/backend/models/onnxruntime/rvc/native_graph.ixx", "family": "torch", "token": "torch::Tensor", "count": 3},
      {"file": "code/backend/models/onnxruntime/rvc/native_graph.ixx", "family": "torch", "token": "torch::kCPU", "count": 1},
      {"file": "code/backend/models/onnxruntime/rvc/native_graph.ixx", "family": "torch", "token": "torch::kFloat32", "count": 1},
      {"file": "code/backend/models/onnxruntime/rvc/native_graph.ixx", "family": "torch", "token": "torch::kInt64", "count": 3},
      {"file": "code/backend/models/onnxruntime/rvc/native_graph.ixx", "family": "torch", "token": "torch::tensor", "count": 1},
      {"file": "code/backend/models/torch/apollo/apollo.ixx", "family": "torch", "token": "torch::Tensor", "count": 15},
      {"file": "code/backend/models/torch/bandit/common/bandit.ixx", "family": "torch", "token": "torch::Tensor", "count": 14},
      {"file": "code/backend/models/torch/demucs/common/wave_demucs.ixx", "family": "torch", "token": "torch::Tensor", "count": 5},
      {"file": "code/backend/models/torch/demucs/htdemucs/htdemucs.ixx", "family": "torch", "token": "torch::Tensor", "count": 4},
      {"file": "code/backend/models/torch/gsv/common/acoustic/acoustic.ixx", "family": "torch", "token": "torch::Tensor", "count": 19},
      {"file": "code/backend/models/torch/gsv/common/acoustic/acoustic.ixx", "family": "torch", "token": "torch::jit::Module", "count": 1},
      {"file": "code/backend/models/torch/gsv/common/reference_audio/reference_audio.ixx", "family": "torch", "token": "torch::Device", "count": 1},
      {"file": "code/backend/models/torch/gsv/common/reference_audio/reference_audio.ixx", "family": "torch", "token": "torch::Tensor", "count": 20},
      {"file": "code/backend/models/torch/gsv/common/src/model/model_api_types.ixx", "family": "c10", "token": "c10::AnyType::get", "count": 2},
      {"file": "code/backend/models/torch/gsv/common/src/model/model_api_types.ixx", "family": "c10", "token": "c10::Dict", "count": 1},
      {"file": "code/backend/models/torch/gsv/common/src/model/model_api_types.ixx", "family": "c10", "token": "c10::IValue", "count": 4},
      {"file": "code/backend/models/torch/gsv/common/src/model/model_api_types.ixx", "family": "torch", "token": "torch::Device", "count": 2},
      {"file": "code/backend/models/torch/gsv/common/src/model/model_api_types.ixx", "family": "torch", "token": "torch::ScalarType", "count": 2},
      {"file": "code/backend/models/torch/gsv/common/src/model/model_api_types.ixx", "family": "torch", "token": "torch::Tensor", "count": 14},
      {"file": "code/backend/models/torch/gsv/common/src/model/model_api_types.ixx", "family": "torch", "token": "torch::jit", "count": 1},
      {"file": "code/backend/models/torch/gsv/common/src/model/model_api_types.ixx", "family": "torch", "token": "torch::jit::Module", "count": 2},
      {"file": "code/backend/models/torch/gsv/common/src/pipeline/pipeline_api_types.ixx", "family": "torch", "token": "torch::Tensor", "count": 34},
      {"file": "code/backend/models/torch/gsv/common/src/pipeline/pipeline_api_types.ixx", "family": "torch", "token": "torch::jit", "count": 1},
      {"file": "code/backend/models/torch/gsv/common/t2s/t2s.ixx", "family": "ATen", "token": "at::ScalarType", "count": 1},
      {"file": "code/backend/models/torch/gsv/common/t2s/t2s.ixx", "family": "ATen", "token": "at::Tensor", "count": 25},
      {"file": "code/backend/models/torch/gsv/common/t2s/t2s.ixx", "family": "c10", "token": "c10::Device", "count": 2},
      {"file": "code/backend/models/torch/gsv/common/t2s/t2s.ixx", "family": "c10", "token": "c10::List", "count": 6},
      {"file": "code/backend/models/torch/gsv/common/t2s/t2s.ixx", "family": "c10", "token": "c10::StreamId", "count": 1},
      {"file": "code/backend/models/torch/gsv/common/t2s/t2s.ixx", "family": "c10", "token": "c10::intrusive_ptr", "count": 1},
      {"file": "code/backend/models/torch/gsv/common/t2s/t2s.ixx", "family": "c10", "token": "c10::ivalue::Object", "count": 1},
      {"file": "code/backend/models/torch/gsv/common/t2s/t2s.ixx", "family": "torch", "token": "torch::Device", "count": 2},
      {"file": "code/backend/models/torch/gsv/common/t2s/t2s.ixx", "family": "torch", "token": "torch::Tensor", "count": 18},
      {"file": "code/backend/models/torch/gsv/common/t2s/t2s.ixx", "family": "torch", "token": "torch::jit", "count": 1},
      {"file": "code/backend/models/torch/gsv/common/t2s/t2s.ixx", "family": "torch", "token": "torch::jit::Module", "count": 6},
      {"file": "code/backend/models/torch/gsv/common/text_features/text_features.ixx", "family": "torch", "token": "torch::Tensor", "count": 2},
      {"file": "code/backend/models/torch/hubert/hubert_base/detail/hubert/weights.ixx", "family": "torch", "token": "torch::Device", "count": 1},
      {"file": "code/backend/models/torch/hubert/hubert_base/detail/hubert/weights.ixx", "family": "torch", "token": "torch::ScalarType", "count": 1},
      {"file": "code/backend/models/torch/hubert/hubert_base/detail/hubert/weights.ixx", "family": "torch", "token": "torch::Tensor", "count": 32},
      {"file": "code/backend/models/torch/longcat/longcat_3.5b/dit/aoti_runner.ixx", "family": "ATen", "token": "at::Tensor", "count": 2},
      {"file": "code/backend/models/torch/longcat/longcat_3.5b/dit/dit.ixx", "family": "ATen", "token": "at::Tensor", "count": 8},
      {"file": "code/backend/models/torch/longcat/longcat_3.5b/src/model/model.ixx", "family": "ATen", "token": "at::Tensor", "count": 3},
      {"file": "code/backend/models/torch/longcat/longcat_3.5b/text_encoder/text_encoder.ixx", "family": "ATen", "token": "at::Tensor", "count": 4},
      {"file": "code/backend/models/torch/longcat/longcat_3.5b/vae/vae.ixx", "family": "ATen", "token": "at::Tensor", "count": 4},
      {"file": "code/backend/models/torch/longcat/longcat_3.5b/vae/vae.ixx", "family": "torch", "token": "torch::jit", "count": 1},
      {"file": "code/backend/models/torch/longcat/longcat_3.5b/vae/vae.ixx", "family": "torch", "token": "torch::jit::Module", "count": 2},
      {"file": "code/backend/models/torch/rmvpe/detail/rmvpe/e2e_model.ixx", "family": "torch", "token": "torch::Device", "count": 1},
      {"file": "code/backend/models/torch/rmvpe/detail/rmvpe/e2e_model.ixx", "family": "torch", "token": "torch::ScalarType", "count": 1},
      {"file": "code/backend/models/torch/rmvpe/detail/rmvpe/e2e_model.ixx", "family": "torch", "token": "torch::Tensor", "count": 36},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/core/core_api_types.ixx", "family": "torch", "token": "torch::Tensor", "count": 20},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/index/index_api_types.ixx", "family": "torch", "token": "torch::Tensor", "count": 16},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/io/io_api.ixx", "family": "torch", "token": "torch::Tensor", "count": 13},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/fcpe.ixx", "family": "torch", "token": "torch::Device", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/fcpe.ixx", "family": "torch", "token": "torch::Tensor", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/fcpe.ixx", "family": "torch", "token": "torch::kCPU", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/hubert.ixx", "family": "torch", "token": "torch::Device", "count": 3},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/hubert.ixx", "family": "torch", "token": "torch::ScalarType", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/hubert.ixx", "family": "torch", "token": "torch::Tensor", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/rmvpe.ixx", "family": "torch", "token": "torch::Device", "count": 3},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/rmvpe.ixx", "family": "torch", "token": "torch::ScalarType", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/rmvpe.ixx", "family": "torch", "token": "torch::Tensor", "count": 6},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/roformer.ixx", "family": "torch", "token": "torch::Device", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/roformer.ixx", "family": "torch", "token": "torch::Tensor", "count": 12},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/separation_model.ixx", "family": "torch", "token": "torch::Device", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/separation_model.ixx", "family": "torch", "token": "torch::Tensor", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/synthesizer.ixx", "family": "torch", "token": "torch::Device", "count": 3},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/synthesizer.ixx", "family": "torch", "token": "torch::ScalarType", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/synthesizer.ixx", "family": "torch", "token": "torch::Tensor", "count": 19},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_dsp.ixx", "family": "c10", "token": "c10::complex", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_dsp.ixx", "family": "torch", "token": "torch::Tensor", "count": 4},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_dsp.ixx", "family": "torch", "token": "torch::empty", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_dsp.ixx", "family": "torch", "token": "torch::kCPU", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_dsp.ixx", "family": "torch", "token": "torch::kFloat32", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "ATen", "token": "at::IntArrayRef", "count": 8},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::Device", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::MemoryFormat::ChannelsLast", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::NoGradGuard", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::Tensor", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::adaptive_avg_pool2d", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::batch_norm", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::cat", "count": 15},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::conv2d", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::kFloat32", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::leaky_relu", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::linear", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::lstm", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::relu", "count": 4},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::rsqrt", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::sigmoid", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::upsample_bilinear2d", "count": 4},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/models/vr_network.ixx", "family": "torch", "token": "torch::zeros", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/pipeline/pipeline_api.ixx", "family": "torch", "token": "torch::Device", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/pipeline/pipeline_api.ixx", "family": "torch", "token": "torch::ScalarType", "count": 3},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/pipeline/pipeline_api.ixx", "family": "torch", "token": "torch::Tensor", "count": 14},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/pipeline/pipeline_api.ixx", "family": "torch", "token": "torch::kCPU", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/pipeline/pipeline_api.ixx", "family": "torch", "token": "torch::kFloat32", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/include/rvc/pipeline/pipeline_api.ixx", "family": "torch", "token": "torch::kHalf", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/src/models/detail/detail_api.ixx", "family": "ATen", "token": "at::autocast::clear_cache", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/src/models/detail/detail_api.ixx", "family": "ATen", "token": "at::autocast::decrement_nesting", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/src/models/detail/detail_api.ixx", "family": "ATen", "token": "at::autocast::get_autocast_dtype", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/src/models/detail/detail_api.ixx", "family": "ATen", "token": "at::autocast::increment_nesting", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/src/models/detail/detail_api.ixx", "family": "ATen", "token": "at::autocast::is_autocast_enabled", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/src/models/detail/detail_api.ixx", "family": "ATen", "token": "at::autocast::set_autocast_dtype", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/src/models/detail/detail_api.ixx", "family": "ATen", "token": "at::autocast::set_autocast_enabled", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/src/models/detail/detail_api.ixx", "family": "ATen", "token": "at::kCUDA", "count": 6},
      {"file": "code/backend/models/torch/rvc/common/src/models/detail/detail_api.ixx", "family": "ATen", "token": "at::kHalf", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/src/models/detail/detail_api.ixx", "family": "c10", "token": "c10::make_scope_exit", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/src/models/detail/netg/netg_api.ixx", "family": "torch", "token": "torch::Device", "count": 8},
      {"file": "code/backend/models/torch/rvc/common/src/models/detail/netg/netg_api.ixx", "family": "torch", "token": "torch::ScalarType", "count": 10},
      {"file": "code/backend/models/torch/rvc/common/src/models/detail/netg/netg_api.ixx", "family": "torch", "token": "torch::Tensor", "count": 60},
      {"file": "code/backend/models/torch/rvc/common/src/models/detail/netg/netg_api.ixx", "family": "torch", "token": "torch::kFloat32", "count": 1},
      {"file": "code/backend/models/torch/rvc/common/test/support.ixx", "family": "torch", "token": "torch::Tensor", "count": 4},
      {"file": "code/backend/models/torch/rvc/common/test/support.ixx", "family": "torch", "token": "torch::from_blob", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/test/support.ixx", "family": "torch", "token": "torch::kCPU", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/test/support.ixx", "family": "torch", "token": "torch::kFloat32", "count": 2},
      {"file": "code/backend/models/torch/rvc/common/test/support.ixx", "family": "torch", "token": "torch::kFloat64", "count": 2},
      {"file": "code/backend/models/torch/scnet/scnet.ixx", "family": "torch", "token": "torch::Tensor", "count": 11},
      {"file": "code/backend/models/torch/vr_separator/vr_separator.ixx", "family": "torch", "token": "torch::Device", "count": 2}
    ]
  }
}
"""
# === END ARCHITECTURE BASELINE ===

if __name__ == "__main__":
    raise SystemExit(main())

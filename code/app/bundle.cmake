# DLL 与主程序直接输出到同一目录，由 Ninja 统一调度，无二次复制。
add_custom_target(voc_bundle ALL DEPENDS voc ${voc_gpu_targets})

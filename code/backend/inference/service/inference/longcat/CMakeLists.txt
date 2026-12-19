# LongCat 推理服务：项目契约/会话核心与 tvlib 适配器分离。
#
#   voc_longcat_service_core      公共模块 voc.inference.longcat + 私有 detail 接口；
#                                 只依赖 audio 层纯契约 voc_longcat_profile_api 与 voc_tasks，
#                                 不链接 tvlib，可配合 fake backend 做轻量 CLI 单测。
#   voc_longcat_tvlib_backend     唯一的 tvlib.runtime 消费者，链接 tvlib / tvlib_modules。
#   voc_longcat_service           INTERFACE 伞形目标：业务只链接它；测试只链接 core。
add_library(voc_longcat_service_core STATIC
    longcat_session.cpp
    longcat_assets.cpp)
voc_configure_msvc(voc_longcat_service_core)
target_sources(voc_longcat_service_core PUBLIC FILE_SET CXX_MODULES BASE_DIRS . FILES
    longcat.ixx
    longcat_detail.ixx
    longcat_assets.ixx)
# 音色包“可合成/可试听”规则来自 audio 层纯契约 voc.longcat.profile（审查 R12）：
# longcat_assets.ixx 的公开接口返回该契约的值类型，故用 PUBLIC 传播模块依赖。
target_link_libraries(voc_longcat_service_core PUBLIC voc_longcat_profile_api PRIVATE voc_tasks)

add_library(voc_longcat_tvlib_backend STATIC
    longcat_tvlib_backend.cpp
    longcat_estimate.cpp)
voc_configure_msvc(voc_longcat_tvlib_backend)
target_link_libraries(voc_longcat_tvlib_backend PRIVATE
    voc_longcat_service_core
    tvlib
    tvlib_modules)

add_library(voc_longcat_service INTERFACE)
target_link_libraries(voc_longcat_service INTERFACE
    voc_longcat_service_core
    voc_longcat_tvlib_backend)

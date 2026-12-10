#include "lib/workflows/workshop/voice_export/emotion.h"

#include <array>
#include <cstddef>
#include <utility>

namespace voc::vocsp {
namespace {

struct Rule {
    const char* keyword;
    const char* emotion;
};

// 顺序即优先级：越靠前的越先命中
constexpr std::array<Rule, 34> kEmotionRules{{
    {"哈哈", "开心"}, {"太棒", "开心"}, {"真棒", "开心"}, {"好耶", "开心"}, {"笑", "开心"},
    {"开心", "开心"}, {"高兴", "开心"}, {"快乐", "开心"}, {"兴奋", "兴奋"}, {"惊喜", "惊喜"},
    {"期待", "期待"}, {"激动", "激动"},
    {"谢谢", "温柔"}, {"对不起", "内疚"}, {"抱歉", "内疚"}, {"喜欢", "喜欢"}, {"爱", "喜欢"},
    {"温柔", "温柔"}, {"感动", "感动"}, {"想念", "想念"}, {"担心", "担心"}, {"关心", "关心"},
    {"生气", "严肃"}, {"讨厌", "冷淡"}, {"无聊", "冷淡"}, {"烦", "冷淡"},
    {"害怕", "低沉"}, {"难过", "伤感"}, {"伤心", "伤感"}, {"寂寞", "伤感"},
    {"想象", "想象"}, {"为什么", "疑问"}, {"怎么", "疑问"}, {"吗", "疑问"},
}};

struct SceneRule {
    const char* keyword;
    const char* scene;
};

constexpr std::array<SceneRule, 16> kSceneRules{{
    {"你好", "问候"}, {"早安", "问候"}, {"晚安", "问候"}, {"再见", "告别"},
    {"对不起", "道歉"}, {"抱歉", "道歉"}, {"谢谢", "道谢"},
    {"一起", "邀请"}, {"我们", "聊天"}, {"我是", "自我介绍"},
    {"天气", "感叹"}, {"好美", "感叹"}, {"真美", "感叹"},
    {"为什么", "询问"}, {"告诉我", "询问"}, {"呢", "询问"},
}};

bool contains(std::string_view haystack, const char* needle) {
    return haystack.find(needle) != std::string_view::npos;
}

} // namespace

EmotionTag classify_emotion(std::string_view text) {
    EmotionTag tag{"中性", "聊天"};
    for (const auto& rule : kEmotionRules) {
        if (contains(text, rule.keyword)) {
            tag.emotion = rule.emotion;
            break;
        }
    }
    for (const auto& rule : kSceneRules) {
        if (contains(text, rule.keyword)) {
            tag.scene = rule.scene;
            break;
        }
    }
    return tag;
}

} // namespace voc::vocsp

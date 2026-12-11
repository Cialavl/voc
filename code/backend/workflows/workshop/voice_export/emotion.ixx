export module voc.workshop.emotion;
import std;

// 情绪 / 场景标签：原脚本用 Qwen2-0.5B 生成，本机没有该模型，
// 这里用关键词规则给出确定性的标签（同一套词汇），编号方式与目录命名保持一致。

export namespace voc::vocsp {

struct EmotionTag {
    std::string emotion;   // 例如：开心 / 温柔 / 疑问
    std::string scene;     // 例如：问候 / 道歉 / 聊天
};

EmotionTag classify_emotion(std::string_view text);

} // namespace voc::vocsp

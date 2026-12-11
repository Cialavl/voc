export module voc.foundation.similarity;
import std;

// 文本相似度：与 Python difflib.SequenceMatcher(None,a,b).ratio() 同口径
//   ratio = 2 * M / (len(a) + len(b))，M 为"最长匹配块"递归累加的匹配字符数
// 比较单位是 UTF-8 码点，调用前通常先过 clean_for_match。

export namespace voc::vocsp {

double sequence_ratio(std::string_view a, std::string_view b);

// 覆盖率：期望文本有多少比例被实际文本覆盖（LCS(expected, actual) / len(expected)）。
// 对「ASR 重复输出、插入多字」比 sequence_ratio 稳健得多（短句/带拖音时尤其明显）。
double coverage_ratio(std::string_view expected, std::string_view actual);

} // namespace voc::vocsp

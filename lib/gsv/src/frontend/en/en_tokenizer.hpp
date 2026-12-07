// ============================================================================
// src/frontend/en/en_tokenizer.hpp —— nltk TweetTokenizer().tokenize 的等价实现
//
// 严格复刻 nltk 3.10.4 nltk/tokenize/casual.py:
//   text = _replace_html_entities(text)          // 输入域无 '&'，等价 no-op
//   safe_text = HANG_RE.sub(r"\1\1\1", text)      // ([^\p{L}\p{N}])\1{3,}
//   words = PHONE_WORD_RE.findall(safe_text)      // (URLS|PHONE|EMOTICONS|...|WORD_RE) 的 alternation
//   preserve_case=True -> 不改大小写
//
// **输入契约**：本模块只保证 normalize 输出域（ASCII，字符集 [A-Za-z'.,?!\- ] + 空格）内的等价性。
// 该域内 PHONE/EMOTICONS/HTML/ARROWS/@/#/EMAIL/ZWJ/FLAGS 分支均不可能匹配（需要数字或域外字符），
// 因此实际可达分支只有 URLS(裸域名) 与 WORD_RE 的五个子分支。域外输入行为不做保证（Python 会
// 走其它分支），调用方不应依赖。
// ============================================================================
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace gsv::frontend::en {

// HANG_RE = r"([^\p{L}\p{N}])\1{3,}" -> r"\1\1\1"
std::string hang_collapse(std::string_view text);

// TweetTokenizer().tokenize(text)
std::vector<std::string> tweet_tokenize(std::string_view text);

}  // namespace gsv::frontend::en

export module gsv.frontend.frontend_cli;
import std;
export import gsv.frontend.frontend_types;

export extern "C++" {

// ============================================================================
// src/frontend/frontend_cli.hpp —— 前端 CLI（--frontend-dump）：把 golden 对拍跑起来
//
// 输入 cases 文件格式（Python 生成，单行一个用例，转义：\\ -> \, \n -> 换行, \t, \r）：
//   <escaped UTF-8 text>\n
// 输出（stdout，制表符分隔，norm 用 hex 避免换行/编码问题）：
//   CASE <index>
//   NORM <hex>                     # process 模式：整 chunk norm
//   PHONES <csv>                   # process 模式：整 chunk phones
//   SEG <is_zh> <norm_hex> <phones_csv> <word2ph_csv> <bert_ids_csv>   # 每个 Segment
//   ERR <code> <msg_hex>           # 该用例失败
//   CHUNK <norm_hex> <phones_csv>  # preprocess 模式：每个 chunk
//   CSEG <is_zh> <norm_hex> <phones_csv> <word2ph_csv> <bert_ids_csv>
// ============================================================================

namespace gsv::frontend {

struct FrontendDumpOptions {
    std::filesystem::path cases_path;
    std::filesystem::path data_dir;
    Lang language = Lang::zh;
    std::string method = "cut1"; // text_split_method（preprocess 模式用）
    bool preprocess_mode = false;
};

int run_frontend_dump(const FrontendDumpOptions& options);

}  // namespace gsv::frontend

}

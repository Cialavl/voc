export module voc.cli;
import std;

// 命令行入口，与 GUI 共用业务库。
export int voc_cli_main();
void print_separation_usage();
int separate_command(std::span<const std::string> args);

void print_usage();
bool next_value(const std::vector<std::string>& args, std::size_t& i, std::string& out);
int gsv_models_command(const std::vector<std::string>& args);
int gsv_asr_command(const std::vector<std::string>& args);
int selftest_command(const std::vector<std::string>& args);
int integration_selftest(std::span<const std::string> args);
int slice_command(const std::vector<std::string>& args);
int models_command(const std::vector<std::string>& args);
int vocsp_command(const std::vector<std::string>& args);
int eval_command(const std::vector<std::string>& args);
int transcribe_command(const std::vector<std::string>& args);
int clip_command(const std::vector<std::string>& args);
int synth_command(const std::vector<std::string>& args);
int ctc_refine_command(const std::vector<std::string>& args);
int gold_command(const std::vector<std::string>& args);
int review_command(const std::vector<std::string>& args);
int score_command(const std::vector<std::string>& args);
int ctc_command(const std::vector<std::string>& args);

export module gsv.training.publication;
import std;

export extern "C++" {

namespace gsv::train {

void validate_experiment_name(std::string_view name);
void publish_training_file(const std::filesystem::path& path,
                           const std::function<void(std::ostream&)>& write);
void publish_checkpoint_alias(const std::filesystem::path& saved, const std::filesystem::path& alias);
std::filesystem::path publish_inference_weight(const std::filesystem::path& saved,
    const std::filesystem::path& directory, std::string_view family, std::string_view version,
    const std::string& filename);
void prune_training_checkpoints(const std::filesystem::path& keep, std::string_view prefix,
                                std::string_view suffix);

} // namespace gsv::train

}

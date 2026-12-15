import std;
import gsv.training.api;
import gsv.training.backend;
import gsv.training.job;
import gsv.training.torch_session;

// Composition wiring smoke check for the backend-owned TorchTrainingSession:
// this executable links gsv_training + voc_gsv_training_backend (the
// composition-root interface target). It verifies that the /INCLUDE registrar
// installs the Torch backend before main, that repeated explicit installs are
// idempotent, and that the business facade really dispatches to the backend
// (its argument validation rejects an empty request) without running training.

namespace {
using namespace gsv::train;

void require(bool ok, std::string_view message) {
    if (!ok) throw std::runtime_error(std::string(message));
}

bool contains(std::string_view text, std::string_view needle) { return text.find(needle) != std::string_view::npos; }

} // namespace

int main() {
    try {
        const auto installed = training_backend();
        require(static_cast<bool>(installed),
                "voc_gsv_training_backend registrar did not install the Torch training session");
        install_torch_training_session();
        const auto again = training_backend();
        require(again.get() == installed.get(), "explicit install must not replace or duplicate the installed backend");

        bool validation_reached_backend = false;
        try {
            (void)run_training_job({}, {}, {});
        } catch (const std::invalid_argument& error) {
            validation_reached_backend = contains(error.what(), "请提供训练数据集、模型目录、文本前端、输出目录及正数训练参数");
        }
        require(validation_reached_backend,
                "business run_training_job must dispatch to TorchTrainingSession validation without backend missing diagnostic");

        uninstall_training_backend();
        require(!training_backend(), "uninstall clears the auto-installed backend");
        bool missing_diagnostic = false;
        try {
            (void)run_training_job({}, {}, {});
        } catch (const std::runtime_error& error) {
            missing_diagnostic = contains(error.what(), "训练后端尚未安装");
        }
        require(missing_diagnostic, "uninstalled backend must produce the explicit missing-backend diagnostic");

        install_torch_training_session();
        const auto re_installed = training_backend();
        require(re_installed && re_installed.get() != installed.get(), "explicit install after uninstall creates a fresh session");
        install_torch_training_session();
        require(training_backend().get() == re_installed.get(), "repeated explicit install is idempotent");
        std::println("gsv training backend wiring checks: pass");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "gsv training backend wiring checks failed: " << error.what() << '\n';
        return 1;
    }
}

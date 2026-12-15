export module voc.inference.service.rvc.cache;
import std;
import voc.foundation.file_identity;
import voc.foundation.paths;

export namespace voc::inference {
struct ConversionKey {
    std::string root, device, precision;
    int device_index;
    FileIdentity model, index, hubert, config, rmvpe, fcpe;
    bool operator==(const ConversionKey&) const = default;
};

inline ConversionKey conversion_key(const std::string& root, const std::string& model,
                                    const std::string& index, const std::string& device,
                                    int device_index, const std::string& precision) {
    const auto asset = [&](const char* name) { return file_identity(path_join(root, name)); };
    return {root, device, precision, device_index, file_identity(model), file_identity(index),
            asset("assets/hubert_base/pytorch_model.bin"), asset("assets/hubert_base/config.json"),
            asset("assets/rmvpe/rmvpe.pt"), asset("assets/fcpe/fcpe.pt")};
}
}

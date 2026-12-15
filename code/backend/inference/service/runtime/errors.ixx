export module voc.inference.service.errors;
import std;

export namespace voc::inference {

// Why a project GPU service could not be opened. This intentionally separates
// plugin discovery/ABI problems from device availability and model errors.
enum class LoadFailure {
    None,
    Disabled,
    UnknownBackend,
    NoCandidate,
    InvalidCandidate,
    ModuleLoadFailed,
    MissingHandshake,
    MissingExport,
    AbiOrCapabilityRejected,
    ModuleReferenceFailed,
};

struct LoadDiagnostic {
    LoadFailure kind = LoadFailure::None;
    unsigned long win32_error = 0;
    std::filesystem::path candidate;
    // Comma-separated export names for MissingExport, empty otherwise.
    std::string missing_export;

    explicit operator bool() const noexcept { return kind != LoadFailure::None; }
};

inline std::string_view load_failure_name(LoadFailure kind) noexcept {
    switch (kind) {
    case LoadFailure::None: return "none";
    case LoadFailure::Disabled: return "disabled";
    case LoadFailure::UnknownBackend: return "unknown-backend";
    case LoadFailure::NoCandidate: return "no-candidate";
    case LoadFailure::InvalidCandidate: return "invalid-candidate";
    case LoadFailure::ModuleLoadFailed: return "module-load-failed";
    case LoadFailure::MissingHandshake: return "missing-handshake";
    case LoadFailure::MissingExport: return "missing-export";
    case LoadFailure::AbiOrCapabilityRejected: return "abi-or-capability-rejected";
    case LoadFailure::ModuleReferenceFailed: return "module-reference-failed";
    }
    return "unknown";
}

inline std::string describe(const LoadDiagnostic& diagnostic) {
    std::string text(load_failure_name(diagnostic.kind));
    if (!diagnostic.candidate.empty()) {
        const auto candidate = diagnostic.candidate.generic_u8string();
        text += " [";
        text.append(reinterpret_cast<const char*>(candidate.data()), candidate.size());
        text += "]";
    }
    if (diagnostic.win32_error != 0 || !diagnostic.missing_export.empty()) {
        text += " (";
        if (diagnostic.win32_error != 0) text += "win32=" + std::to_string(diagnostic.win32_error);
        if (!diagnostic.missing_export.empty()) {
            if (diagnostic.win32_error != 0) text += ", ";
            text += "export=" + diagnostic.missing_export;
        }
        text += ")";
    }
    return text;
}

}

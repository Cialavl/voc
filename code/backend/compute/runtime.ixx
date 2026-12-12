export module voc.compute.runtime;
import std;

export namespace voc::compute {
bool cuda_available();
std::size_t cuda_device_count();
void validate_devices(std::string_view spec);

// A sampler owns one independent generator for all permutations in an epoch.
class Permutations {
public:
    explicit Permutations(std::uint64_t seed);
    ~Permutations();
    std::vector<std::size_t> next(std::size_t count);
private:
    struct State;
    std::unique_ptr<State> state_;
};
}

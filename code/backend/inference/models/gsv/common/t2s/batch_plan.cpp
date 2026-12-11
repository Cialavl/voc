module;

#include <cmath>

module gsv.t2s.plan;
import std;

extern "C++" {
namespace gsv::pipeline {
namespace {

double batch_mean(const std::vector<std::int64_t>& lengths, const std::vector<std::size_t>& order,
                  std::size_t pos, std::size_t pos_end) {
    double sum = 0.0;
    for (std::size_t i = pos; i < pos_end; ++i) {
        sum += static_cast<double>(lengths[order[i]]);
    }
    return sum / static_cast<double>(pos_end - pos);
}

}  // namespace

std::vector<BatchGroup> plan_text_batches(const std::vector<std::int64_t>& norm_lengths,
                                          const BatchPlanOptions& options) {
    std::vector<BatchGroup> groups;
    const std::size_t count = norm_lengths.size();
    if (count == 0) {
        return groups;
    }
    const std::size_t batch_size = static_cast<std::size_t>(std::max(1, options.batch_size));

    if (options.split_bucket) {
        // 官方 index_and_len_list.sort(key=lambda x: x[1])：按长度升序（稳定排序保持原下标顺序）
        std::vector<std::size_t> order(count);
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
            return norm_lengths[lhs] < norm_lengths[rhs];
        });

        std::size_t pos = 0;
        while (pos < count) {
            std::size_t pos_end = std::min(pos + batch_size, count);
            while (pos < pos_end) {
                const double mean = batch_mean(norm_lengths, order, pos, pos_end);
                const double score =
                    static_cast<double>(norm_lengths[order[pos + (pos_end - pos) / 2]]) / (mean + 1e-8);
                if (score >= options.threshold || (pos_end - pos) == 1) {
                    BatchGroup group;
                    group.indices.assign(order.begin() + static_cast<std::ptrdiff_t>(pos),
                                         order.begin() + static_cast<std::ptrdiff_t>(pos_end));
                    groups.push_back(std::move(group));
                    pos = pos_end;
                    break;
                }
                --pos_end;
            }
        }
    } else {
        for (std::size_t begin = 0; begin < count; begin += batch_size) {
            const std::size_t end = std::min(begin + batch_size, count);
            BatchGroup group;
            group.indices.reserve(end - begin);
            for (std::size_t i = begin; i < end; ++i) {
                group.indices.push_back(i);
            }
            groups.push_back(std::move(group));
        }
    }
    return groups;
}

}  // namespace gsv::pipeline
} // extern "C++"

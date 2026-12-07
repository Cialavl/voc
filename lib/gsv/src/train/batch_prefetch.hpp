// ============================================================================
// gsv_cpp —— src/train/batch_prefetch.hpp
//
// 训练数据加载并行（官方 DataLoader num_workers=4 + persistent_workers + prefetch_factor=2：
// s2_train_v3_lora.py:136-150；AR/data/data_module.py:57-60）。
// C++ 训练特征已在内存（features.pt），"加载"= make_batch 的 pad/copy + 搬设备；
// 这里用 workers 个后台线程 + 有界窗口（workers*2）预取，按 batch 下标顺序交付，
// 保证与单线程完全相同的 batch 内容（产物逐字节一致），只是把 CPU 组装与 GPU 计算重叠。
// 本头文件不 include torch（Batch 是模板参数）。
// ============================================================================
#pragma once

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace gsv::train {

template <typename Batch>
class BatchPrefetcher {
public:
    BatchPrefetcher() = default;
    ~BatchPrefetcher() { stop(); }
    BatchPrefetcher(const BatchPrefetcher&) = delete;
    BatchPrefetcher& operator=(const BatchPrefetcher&) = delete;

    // batch_count 个 batch；loader(i) 产出第 i 个 batch。workers<=0 时退化为同步调用。
    void start(std::size_t batch_count, int workers, std::function<Batch(std::size_t)> loader) {
        stop();
        // stop() 会把 stopping_ 置 true；复用对象时必须复位，否则 worker 立即退出、get() 永久等待（死锁）。
        stopping_ = false;
        loader_ = std::move(loader);
        batch_count_ = batch_count;
        workers_ = workers > 0 ? workers : 0;
        next_ = 0;
        consumed_ = 0;
        error_ = nullptr;
        if (workers_ == 0 || batch_count_ == 0) return;
        slots_.clear();
        slots_.resize(batch_count_);
        ready_ = std::vector<char>(batch_count_, 0);
        window_ = static_cast<std::size_t>(workers_) * 2;
        for (int i = 0; i < workers_; ++i) {
            threads_.emplace_back([this] { worker(); });
        }
    }

    [[nodiscard]] bool enabled() const { return workers_ > 0; }

    // 取第 index 个 batch（阻塞等待该 batch 就绪）
    Batch get(std::size_t index) {
        if (workers_ == 0) return loader_(index);
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [this, index] { return ready_[index] != 0 || error_ != nullptr; });
        if (error_ != nullptr) std::rethrow_exception(error_);
        Batch batch = std::move(slots_[index]);
        slots_[index] = Batch{};
        consumed_ = index + 1;
        lock.unlock();
        condition_.notify_all();
        return batch;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        condition_.notify_all();
        for (auto& thread : threads_) {
            if (thread.joinable()) thread.join();
        }
        threads_.clear();
        workers_ = 0;
        slots_.clear();
        ready_.clear();
        loader_ = nullptr;
    }

private:
    void worker() {
        for (;;) {
            std::size_t index = 0;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                condition_.wait(lock, [this] {
                    return stopping_ || error_ != nullptr ||
                           (next_ < batch_count_ && next_ < consumed_ + window_);
                });
                if (stopping_ || error_ != nullptr || next_ >= batch_count_) return;
                index = next_++;
            }
            try {
                Batch batch = loader_(index);
                std::lock_guard<std::mutex> lock(mutex_);
                slots_[index] = std::move(batch);
                ready_[index] = 1;
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (error_ == nullptr) error_ = std::current_exception();
            }
            condition_.notify_all();
        }
    }

    std::function<Batch(std::size_t)> loader_;
    std::vector<Batch> slots_;
    std::vector<char> ready_;
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable condition_;
    std::size_t batch_count_ = 0;
    std::size_t next_ = 0;
    std::size_t consumed_ = 0;
    std::size_t window_ = 0;
    int workers_ = 0;
    bool stopping_ = false;
    std::exception_ptr error_;
};

}  // namespace gsv::train

export module audio_io;
import std.compat;

export int64_t trim_tail(const float* x, int64_t n, int sr) {
    const int win = sr / 100;
    int64_t nw = n / win;
    if (nw < 10) return n;
    std::vector<float> rms(nw);
    float mx = 0;
    for (int64_t i = 0; i < nw; i++) {
        double s = 0;
        for (int j = 0; j < win; j++) s += (double)x[i * win + j] * x[i * win + j];
        rms[i] = (float)std::sqrt(s / win);
        if (rms[i] > mx) mx = rms[i];
    }
    float thr = std::max(1e-4f, 0.02f * mx);
    int64_t last = nw - 1;
    while (last > 0 && rms[last] < thr) last--;
    int64_t end = (last + 1) * win + (int64_t)(0.3 * sr);
    return end < n ? end : n;
}

export void write_wav(const std::string& path, const float* data, int64_t n, int sr) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    auto w32 = [&](auto v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto w16 = [&](auto v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    uint32_t db = (uint32_t)(n * 2);
    f.write("RIFF", 4); w32(36 + db); f.write("WAVE", 4);
    f.write("fmt ", 4); w32(16); w16(1); w16(1);
    w32((uint32_t)sr); w32((uint32_t)(sr * 2)); w16(2); w16(16);
    f.write("data", 4); w32(db);
    std::vector<int16_t> buf((size_t)n);
    for (int64_t i = 0; i < n; i++)
        buf[i] = (int16_t)std::lrintf(std::clamp(data[i], -1.0f, 1.0f) * 32767.0f);
    f.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)n * 2);
}

#include "lib/audio/buffer/audio_clip.h"

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"

#include <windows.h>

#include <vector>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

namespace voc {
namespace {

std::uint32_t rd32(const unsigned char* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24); }
std::uint16_t rd16(const unsigned char* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }

struct Chunk {
	std::uint16_t format = 1;
	std::uint16_t channels = 1;
	std::uint32_t sample_rate = 0;
	std::uint16_t bits = 16;
	std::size_t data_offset = 0;
	std::size_t data_size = 0;
};

bool parse_header(std::ifstream& f, Chunk& out) {
	char hdr[12];
	f.read(hdr, 12);
	if (!f || std::memcmp(hdr, "RIFF", 4) != 0 || std::memcmp(hdr + 8, "WAVE", 4) != 0) return false;
	while (f) {
		char id[4];
		unsigned char sz[4];
		f.read(id, 4);
		f.read(reinterpret_cast<char*>(sz), 4);
		if (!f) return false;
		const std::uint32_t size = rd32(sz);
		const std::streampos body = f.tellg();
		if (std::memcmp(id, "fmt ", 4) == 0) {
			std::vector<unsigned char> buf(std::min<std::uint32_t>(size, 64));
			f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
			if (buf.size() < 16) return false;
			out.format = rd16(buf.data());
			out.channels = rd16(buf.data() + 2);
			out.sample_rate = rd32(buf.data() + 4);
			out.bits = rd16(buf.data() + 14);
			if (out.format == 0xFFFE && buf.size() >= 40) out.format = rd16(buf.data() + 24);   // WAVE_FORMAT_EXTENSIBLE
		} else if (std::memcmp(id, "data", 4) == 0) {
			out.data_offset = static_cast<std::size_t>(body);
			out.data_size = size;
			return true;
		}
		f.seekg(body + static_cast<std::streamoff>(size + (size & 1u)));
	}
	return false;
}

bool decode(const Chunk& c, const std::vector<unsigned char>& raw, AudioClip& clip) {
	if (c.channels == 0 || c.sample_rate == 0) return false;
	const int bytes = c.bits / 8;
	if (bytes <= 0) return false;
	const std::size_t frames = raw.size() / (static_cast<std::size_t>(bytes) * c.channels);
	if (frames == 0) return false;
	clip.sample_rate = static_cast<int>(c.sample_rate);
	clip.source_channels = c.channels;
	clip.samples.resize(frames);
	for (std::size_t i = 0; i < frames; ++i) {
		float sum = 0.0f;
		for (int ch = 0; ch < c.channels; ++ch) {
			const unsigned char* p = raw.data() + (i * c.channels + ch) * bytes;
			float v = 0.0f;
			if (c.format == 3 && c.bits == 32) {
				float fv = 0.0f;
				std::memcpy(&fv, p, 4);
				v = fv;
			} else if (c.bits == 16) {
				v = static_cast<float>(static_cast<std::int16_t>(rd16(p))) / 32768.0f;
			} else if (c.bits == 24) {
				std::int32_t s = (static_cast<std::int32_t>(p[2]) << 24) | (static_cast<std::int32_t>(p[1]) << 16)
					| (static_cast<std::int32_t>(p[0]) << 8);
				v = static_cast<float>(s >> 8) / 8388608.0f;
			} else if (c.bits == 32) {
				v = static_cast<float>(static_cast<std::int32_t>(rd32(p))) / 2147483648.0f;
			} else if (c.bits == 8) {
				v = (static_cast<float>(p[0]) - 128.0f) / 128.0f;
			}
			sum += v;
		}
		clip.samples[i] = sum / static_cast<float>(c.channels);
	}
	return true;
}

} // namespace

void AudioClip::clear() {
	sample_rate = 0;
	source_channels = 1;
	samples.clear();
}

bool AudioClip::load(const std::string& path) {
	clear();
	std::ifstream f(utf8_to_wide(path), std::ios::binary);
	if (!f) return false;
	Chunk c;
	if (!parse_header(f, c)) return false;
	f.seekg(static_cast<std::streamoff>(c.data_offset));
	std::vector<unsigned char> raw(c.data_size);
	f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
	raw.resize(static_cast<std::size_t>(f.gcount()));
	return decode(c, raw, *this);
}

float wav_duration(const std::string& path) {
	std::ifstream f(utf8_to_wide(path), std::ios::binary);
	if (!f) return 0.0f;
	Chunk c;
	if (!parse_header(f, c)) return 0.0f;
	const int bytes = c.bits / 8;
	if (bytes <= 0 || c.channels == 0 || c.sample_rate == 0) return 0.0f;
	const std::size_t frames = c.data_size / (static_cast<std::size_t>(bytes) * c.channels);
	return static_cast<float>(frames) / static_cast<float>(c.sample_rate);
}

bool wav_info(const std::string& path, WavInfo& out) {
	out = WavInfo{};
	std::ifstream f(utf8_to_wide(path), std::ios::binary);
	if (!f) return false;
	Chunk c;
	if (!parse_header(f, c)) return false;
	const int bytes = c.bits / 8;
	if (bytes <= 0 || c.channels == 0 || c.sample_rate == 0) return false;
	const std::size_t frames = c.data_size / (static_cast<std::size_t>(bytes) * c.channels);
	out.sample_rate = static_cast<int>(c.sample_rate);
	out.channels = static_cast<int>(c.channels);
	out.bits = static_cast<int>(c.bits);
	out.seconds = static_cast<float>(frames) / static_cast<float>(c.sample_rate);
	return true;
}

} // namespace voc

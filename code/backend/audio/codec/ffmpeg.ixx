export module voc.audio.ffmpeg;
import std;

// Buffers belong to the module that allocated them. The receiver copies each frame
// before returning. Negative results use FFmpeg error codes.
export using GsvAudioSink = bool (*)(void*, const float*, int frames, int channels, int rate, std::uint32_t mask);
export using GsvDecodeAudio = int (*)(const char* utf8_path, const char* demuxer, GsvAudioSink, void*);

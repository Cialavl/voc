#include "ffmpeg_api.h"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswresample/swresample.h>
}

import std;

namespace {
template<auto Free>
struct FreeResource {
    template<class T> void operator()(T* p) const { Free(&p); }
};

int decode(const char* path, int target_rate, bool preserve_channels, VocAudioSink sink, void* user) {
    if (target_rate < 0) return AVERROR(EINVAL);
    AVFormatContext* raw = nullptr;
    AVDictionary* settings = nullptr;
    // Probe the actual container once. Keep demuxing local and reject playlists.
    int result = av_dict_set(&settings, "protocol_whitelist", "file", 0);
    if (result >= 0) result = av_dict_set(&settings, "format_whitelist",
        "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,ogg,mp3,aac,flac,asf,wav,avi,mpeg,mpegts,"
        "aiff,ape,wv,ac3,eac3,flv,caf,amr,au,dsf,tta,w64,mpc,mpc8,alaw,mulaw", 0);
    if (result >= 0) result = avformat_open_input(&raw, path, nullptr, &settings);
    av_dict_free(&settings);
    if (result < 0) return result;
    std::unique_ptr<AVFormatContext,FreeResource<avformat_close_input>> format(raw);
    result = avformat_find_stream_info(raw, nullptr);
    if (result < 0) return result;
    const AVCodec* codec = nullptr;
    const int stream = av_find_best_stream(raw, AVMEDIA_TYPE_AUDIO, -1, -1, &codec, 0);
    if (stream < 0) return stream;
    std::unique_ptr<AVCodecContext,FreeResource<avcodec_free_context>> context(avcodec_alloc_context3(codec));
    std::unique_ptr<AVPacket,FreeResource<av_packet_free>> packet(av_packet_alloc());
    std::unique_ptr<AVFrame,FreeResource<av_frame_free>> frame(av_frame_alloc());
    if (!context || !packet || !frame) return AVERROR(ENOMEM);
    result = avcodec_parameters_to_context(context.get(), raw->streams[stream]->codecpar);
    if (result < 0) return result;
    context->pkt_timebase = raw->streams[stream]->time_base;
    context->err_recognition |= AV_EF_EXPLODE;
    result = avcodec_open2(context.get(), codec, nullptr);
    if (result < 0) return result;
    std::unique_ptr<SwrContext,FreeResource<swr_free>> converter;
    AVChannelLayout layout{};
    struct ReleaseLayout { AVChannelLayout& value; ~ReleaseLayout() { av_channel_layout_uninit(&value); } } release{layout};
    int rate = 0, sample_format = -1;
    std::vector<float> interleaved;
    const auto convert = [&](std::uint8_t** data, int frames) -> int {
        const int channels = preserve_channels ? layout.nb_channels : 1;
        const auto out_rate = target_rate ? target_rate : rate;
        const auto capacity = swr_get_out_samples(converter.get(), frames);
        if (capacity < 0) return capacity;
        interleaved.resize(static_cast<std::size_t>(channels) * capacity);
        auto* output = reinterpret_cast<std::uint8_t*>(interleaved.data());
        const int count = swr_convert(converter.get(), &output, capacity, data, frames);
        if (count <= 0) return count;
        const auto mask = preserve_channels && layout.order == AV_CHANNEL_ORDER_NATIVE && layout.u.mask <= UINT32_MAX
                            ? static_cast<std::uint32_t>(layout.u.mask) : 0u;
        if (!sink(user, interleaved.data(), count, channels, out_rate, mask, layout.nb_channels))
            return AVERROR_EXTERNAL;
        return count;
    };
    const auto receive = [&]() -> int {
        int next;
        while ((next = avcodec_receive_frame(context.get(),frame.get())) >= 0) {
            if (frame->flags & AV_FRAME_FLAG_CORRUPT) return AVERROR_INVALIDDATA;
            const int channels = frame->ch_layout.nb_channels;
            if (channels <= 0 || channels > 256 || frame->sample_rate <= 0 || frame->nb_samples <= 0)
                return AVERROR_INVALIDDATA;
            if (!converter) {
                rate = frame->sample_rate;
                sample_format = frame->format;
                next = av_channel_layout_copy(&layout, &frame->ch_layout);
                if (next < 0) return next;
                SwrContext* swr = nullptr;
                AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
                next = swr_alloc_set_opts2(&swr, preserve_channels ? &layout : &mono, AV_SAMPLE_FMT_FLT,
                                           target_rate ? target_rate : rate, &layout,
                                           static_cast<AVSampleFormat>(sample_format), rate, 0, nullptr);
                converter.reset(swr);
                if (next < 0) return next;
                next = swr_init(swr);
                if (next < 0) return next;
            } else if (rate != frame->sample_rate || sample_format != frame->format ||
                       av_channel_layout_compare(&layout,&frame->ch_layout) != 0) {
                return AVERROR_INPUT_CHANGED;
            }
            next = convert(frame->extended_data, frame->nb_samples);
            if (next < 0) return next;
            av_frame_unref(frame.get());
        }
        return (next == AVERROR(EAGAIN) || next == AVERROR_EOF) ? 0 : next;
    };
    while ((result = av_read_frame(raw,packet.get())) >= 0) {
        if (packet->stream_index == stream) {
            if (packet->flags & AV_PKT_FLAG_CORRUPT) return AVERROR_INVALIDDATA;
            result = avcodec_send_packet(context.get(),packet.get());
            if (result < 0) return result;
            result = receive();
            if (result < 0) return result;
        }
        av_packet_unref(packet.get());
    }
    if (result != AVERROR_EOF) return result;
    result = avcodec_send_packet(context.get(),nullptr);
    if (result < 0) return result;
    result = receive();
    if (result < 0) return result;
    if (!converter) return AVERROR_INVALIDDATA;
    // Drain the resampling delay as well as the codec delay.
    do { result = convert(nullptr, 0); } while (result > 0);
    return result;
}
} // namespace

extern "C" int voc_decode_audio_v1(const char* path, int rate, bool preserve_channels, VocAudioSink sink,
                                   void* user, char* message, size_t capacity) noexcept {
    int result = AVERROR_EXTERNAL;
    try {
        result = path && sink ? decode(path, rate, preserve_channels, sink, user) : AVERROR(EINVAL);
    } catch (const std::bad_alloc&) {
        result = AVERROR(ENOMEM);
    } catch (...) {
        result = AVERROR_EXTERNAL;
    }
    if (result < 0 && message && capacity)
        av_strerror(result, message, capacity);
    return result;
}

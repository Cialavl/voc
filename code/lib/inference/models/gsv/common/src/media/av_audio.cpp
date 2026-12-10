#include "av_audio.h"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswresample/swresample.h>
}
#include <memory>
#include <vector>
#include <limits>

namespace {
template<auto Free>
struct FreeResource {
    template<class T> void operator()(T* p) const { Free(&p); }
};

int decode(const char* path, const char* demuxer, GsvAudioSink sink, void* user) {
    const AVInputFormat* input = av_find_input_format(demuxer);
    if (!input) return AVERROR_DEMUXER_NOT_FOUND;
    AVFormatContext* raw = nullptr;
    AVDictionary* settings = nullptr;
    av_dict_set(&settings, "protocol_whitelist", "file", 0);
    int result = avformat_open_input(&raw, path, input, &settings);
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
    result = avcodec_open2(context.get(), codec, nullptr);
    if (result < 0) return result;
    std::unique_ptr<SwrContext,FreeResource<swr_free>> converter;
    AVChannelLayout layout{};
    struct ReleaseLayout { AVChannelLayout& value; ~ReleaseLayout() { av_channel_layout_uninit(&value); } } release{layout};
    int rate = 0, sample_format = -1;
    std::vector<float> interleaved;
    const auto receive = [&]() -> int {
        int next;
        while ((next = avcodec_receive_frame(context.get(),frame.get())) >= 0) {
            const int channels = frame->ch_layout.nb_channels;
            if (channels <= 0 || channels > 256 || frame->sample_rate <= 0 || frame->nb_samples <= 0)
                return AVERROR_INVALIDDATA;
            if (!converter) {
                rate = frame->sample_rate;
                sample_format = frame->format;
                next = av_channel_layout_copy(&layout, &frame->ch_layout);
                if (next < 0) return next;
                SwrContext* swr = nullptr;
                next = swr_alloc_set_opts2(&swr, &layout, AV_SAMPLE_FMT_FLT, rate, &layout,
                                           static_cast<AVSampleFormat>(sample_format), rate, 0, nullptr);
                converter.reset(swr);
                if (next < 0) return next;
                next = swr_init(swr);
                if (next < 0) return next;
            } else if (rate != frame->sample_rate || sample_format != frame->format ||
                       av_channel_layout_compare(&layout,&frame->ch_layout) != 0) {
                return AVERROR_INPUT_CHANGED;
            }
            interleaved.resize(static_cast<std::size_t>(channels)*frame->nb_samples);
            auto* output = reinterpret_cast<std::uint8_t*>(interleaved.data());
            const int count = swr_convert(converter.get(), &output, frame->nb_samples,
                                          frame->extended_data, frame->nb_samples);
            if (count < 0) return count;
            const auto mask = layout.order == AV_CHANNEL_ORDER_NATIVE && layout.u.mask <= UINT32_MAX
                                ? static_cast<std::uint32_t>(layout.u.mask) : 0u;
            if (!sink(user, interleaved.data(), count, channels, rate, mask)) return AVERROR_EXTERNAL;
            av_frame_unref(frame.get());
        }
        return (next == AVERROR(EAGAIN) || next == AVERROR_EOF) ? 0 : next;
    };
    while ((result = av_read_frame(raw,packet.get())) >= 0) {
        if (packet->stream_index == stream) {
            result = avcodec_send_packet(context.get(),packet.get());
            if (result < 0) return result;
            result = receive();
            if (result < 0) return result;
        }
        av_packet_unref(packet.get());
    }
    if (result != AVERROR_EOF) return result;
    result = avcodec_send_packet(context.get(),nullptr);
    return result < 0 ? result : receive();
}
} // namespace

extern "C" __declspec(dllexport) int gsv_decode_audio_v1(const char* path, const char* demuxer,
                                                         GsvAudioSink sink, void* user) noexcept {
    try {
        return decode(path,demuxer,sink,user);
    } catch (const std::bad_alloc&) {
        return AVERROR(ENOMEM);
    } catch (...) {
        return AVERROR_EXTERNAL;
    }
}

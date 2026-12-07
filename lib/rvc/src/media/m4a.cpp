#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <memory>
#include <new>
#include <string_view>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
}

namespace {
template <auto Free> struct Release {
    template <class T> void operator()(T *p) const { Free(&p); }
};
struct Output {
    AVFormatContext *ctx = nullptr;
    ~Output() {
        if (ctx) {
            avio_closep(&ctx->pb);
            avformat_free_context(ctx);
        }
    }
};
struct AvError {
    int code;
};
void check(int result) {
    if (result < 0)
        throw AvError{result};
}

void encode(const char *path, const float *pcm, int64_t samples, int channels, int rate, int kbps,
            const char *name, int quality) {
    const AVCodec *codec = avcodec_find_encoder_by_name(name);
    if (!codec || codec->type != AVMEDIA_TYPE_AUDIO)
        throw AvError{AVERROR_ENCODER_NOT_FOUND};
    Output output;
    check(avformat_alloc_output_context2(&output.ctx, nullptr, "ipod", path));
    std::unique_ptr<AVCodecContext, Release<avcodec_free_context>> ctx(avcodec_alloc_context3(codec));
    std::unique_ptr<AVPacket, Release<av_packet_free>> packet(av_packet_alloc());
    std::unique_ptr<AVFrame, Release<av_frame_free>> frame(av_frame_alloc());
    if (!ctx || !packet || !frame)
        throw std::bad_alloc();
    const void *choices = nullptr;
    int count = 0;
    check(avcodec_get_supported_config(ctx.get(), codec, AV_CODEC_CONFIG_SAMPLE_FORMAT, 0, &choices, &count));
    const auto *formats = static_cast<const AVSampleFormat *>(choices);
    ctx->sample_fmt = count ? formats[0] : AV_SAMPLE_FMT_FLTP;
    ctx->sample_rate = rate;
    ctx->time_base = {1, rate};
    ctx->bit_rate = static_cast<int64_t>(kbps) * 1000;
    av_channel_layout_default(&ctx->ch_layout, channels);
    if (output.ctx->oformat->flags & AVFMT_GLOBALHEADER)
        ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    if (std::string_view(name) == "aac_at")
        check(av_opt_set_int(ctx->priv_data, "aac_at_quality", quality, 0));
    check(avcodec_open2(ctx.get(), codec, nullptr));
    AVStream *stream = avformat_new_stream(output.ctx, nullptr);
    if (!stream)
        throw std::bad_alloc();
    stream->time_base = ctx->time_base;
    check(avcodec_parameters_from_context(stream->codecpar, ctx.get()));
    check(avio_open(&output.ctx->pb, path, AVIO_FLAG_WRITE));
    check(avformat_write_header(output.ctx, nullptr));
    SwrContext *raw = nullptr;
    int result = swr_alloc_set_opts2(&raw, &ctx->ch_layout, ctx->sample_fmt, rate, &ctx->ch_layout,
                                     AV_SAMPLE_FMT_FLT, rate, 0, nullptr);
    std::unique_ptr<SwrContext, Release<swr_free>> converter(raw);
    check(result);
    check(swr_init(raw));
    const int block = ctx->frame_size > 0 ? ctx->frame_size : 1024;
    const auto drain = [&] {
        for (;;) {
            const int next = avcodec_receive_packet(ctx.get(), packet.get());
            if (next == AVERROR(EAGAIN) || next == AVERROR_EOF)
                break;
            check(next);
            av_packet_rescale_ts(packet.get(), ctx->time_base, stream->time_base);
            packet->stream_index = stream->index;
            check(av_interleaved_write_frame(output.ctx, packet.get()));
        }
    };
    for (int64_t offset = 0; offset < samples; offset += block) {
        av_frame_unref(frame.get());
        const auto size = static_cast<int>(std::min<int64_t>(block, samples - offset));
        frame->nb_samples = size;
        frame->format = ctx->sample_fmt;
        frame->sample_rate = rate;
        // PyMSS supplies an untimestamped AudioFrame. The muxer assigns its first AAC packet timestamp zero.
        frame->pts = AV_NOPTS_VALUE;
        check(av_channel_layout_copy(&frame->ch_layout, &ctx->ch_layout));
        check(av_frame_get_buffer(frame.get(), 0));
        const auto *input = reinterpret_cast<const uint8_t *>(pcm + offset * channels);
        const int converted = swr_convert(raw, frame->extended_data, size, &input, size);
        check(converted);
        if (converted != size)
            throw AvError{AVERROR_INVALIDDATA};
        check(avcodec_send_frame(ctx.get(), frame.get()));
        drain();
    }
    check(avcodec_send_frame(ctx.get(), nullptr));
    drain();
    check(av_write_trailer(output.ctx));
    check(avio_closep(&output.ctx->pb));
}
} // namespace

extern "C" __declspec(dllexport) int rvc_encode_m4a_v1(const char *path, const float *pcm, int64_t samples,
                                                       int channels, int rate, int kbps, const char *codec,
                                                       int quality, char *message, size_t capacity) noexcept {
    int error = AVERROR_EXTERNAL;
    try {
        if (!path || !pcm || !codec || samples <= 0 || (channels != 1 && channels != 2) || rate <= 0)
            throw AvError{AVERROR(EINVAL)};
        encode(path, pcm, samples, channels, rate, kbps, codec, quality);
        return 0;
    } catch (AvError e) {
        error = e.code;
    } catch (const std::bad_alloc &) {
        error = AVERROR(ENOMEM);
    } catch (...) {
    }
    if (message && capacity)
        av_strerror(error, message, capacity);
    return error;
}

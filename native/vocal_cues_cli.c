/*
 * vocal_cues_cli.c — Standalone zero-ORT, zero-Python single-binary C99 CLI.
 *
 * Optionally embeds Q4/Q8 .vcbin weights at compile time (-DVC_EMBED_WEIGHTS_HEADER="...")
 * for a ~0.92 MiB self-contained executable with zero runtime files or dependencies.
 *
 * Usage:
 *   vocal-cues [--model path.vcbin] [--json] [--filter-wav out.wav] <input.wav>
 *   vocal-cues [--model path.vcbin] --bench
 *
 * Apache-2.0 — Lumonopolis / vocal-cues
 */

#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "vocal_cues_api.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif

#ifdef VC_EMBED_WEIGHTS_HEADER
#include VC_EMBED_WEIGHTS_HEADER
#endif

static uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void wr_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void print_json_string(const char *s) {
    putchar('"');
    for (; s && *s; ++s) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { putchar('\\'); putchar((int)c); }
        else if (c == '\b') fputs("\\b", stdout);
        else if (c == '\f') fputs("\\f", stdout);
        else if (c == '\n') fputs("\\n", stdout);
        else if (c == '\r') fputs("\\r", stdout);
        else if (c == '\t') fputs("\\t", stdout);
        else if (c < 0x20u) printf("\\u%04x", (unsigned)c);
        else putchar((int)c);
    }
    putchar('"');
}

static double now_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

/* Minimal RIFF/WAV reader (PCM16 + IEEE float32, mono or stereo downmix, any sample rate). */
static float *read_wav_mono(const char *path, int32_t *out_sr, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long fsz = ftell(f);
    if (fsz < 44) { fclose(f); return NULL; }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)fsz, f) != (size_t)fsz) { free(buf); fclose(f); return NULL; }
    fclose(f);

    if (memcmp(buf, "RIFF", 4) != 0 || memcmp(buf + 8, "WAVE", 4) != 0) {
        free(buf);
        return NULL;
    }
    uint16_t fmt = 0, ch = 0, bps = 0;
    uint32_t sr = 0;
    const uint8_t *data_ptr = NULL;
    uint32_t data_sz = 0;

    size_t off = 12;
    while (off + 8 <= (size_t)fsz) {
        uint32_t csz = rd_u32(buf + off + 4);
        if (off + 8 + csz > (size_t)fsz) break;
        if (memcmp(buf + off, "fmt ", 4) == 0 && csz >= 16) {
            fmt = rd_u16(buf + off + 8);
            ch = rd_u16(buf + off + 10);
            sr = rd_u32(buf + off + 12);
            bps = rd_u16(buf + off + 22);
        } else if (memcmp(buf + off, "data", 4) == 0) {
            data_ptr = buf + off + 8;
            data_sz = csz;
        }
        off += 8 + csz + (csz & 1u);
    }
    if (!data_ptr || ch == 0 || sr == 0 || (fmt != 1 && fmt != 3)) {
        free(buf);
        return NULL;
    }
    size_t bytes_per_sample = (size_t)(bps / 8);
    if (bytes_per_sample == 0) { free(buf); return NULL; }
    size_t n_frames = (size_t)data_sz / (bytes_per_sample * (size_t)ch);
    float *pcm = (float *)malloc(n_frames * sizeof(float));
    if (!pcm) { free(buf); return NULL; }

    for (size_t i = 0; i < n_frames; ++i) {
        float acc = 0.0f;
        for (uint16_t c = 0; c < ch; ++c) {
            const uint8_t *sp = data_ptr + (i * (size_t)ch + (size_t)c) * bytes_per_sample;
            if (fmt == 1 && bps == 16) {
                int16_t s = (int16_t)rd_u16(sp);
                acc += (float)s * (1.0f / 32768.0f);
            } else if (fmt == 3 && bps == 32) {
                float v;
                memcpy(&v, sp, 4);
                acc += v;
            }
        }
        pcm[i] = acc / (float)ch;
    }
    free(buf);
    *out_sr = (int32_t)sr;
    *out_n = n_frames;
    return pcm;
}

static int write_wav_pcm16(const char *path, const float *pcm, size_t n_samples, int32_t sr) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t data_bytes = (uint32_t)(n_samples * 2u);
    uint8_t hdr[44];
    memcpy(hdr + 0, "RIFF", 4);
    wr_u32(hdr + 4, 36u + data_bytes);
    memcpy(hdr + 8, "WAVEfmt ", 8);
    wr_u32(hdr + 16, 16u);
    wr_u16(hdr + 20, 1u);
    wr_u16(hdr + 22, 1u);
    wr_u32(hdr + 24, (uint32_t)sr);
    wr_u32(hdr + 28, (uint32_t)sr * 2u);
    wr_u16(hdr + 32, 2u);
    wr_u16(hdr + 34, 16u);
    memcpy(hdr + 36, "data", 4);
    wr_u32(hdr + 40, data_bytes);
    if (fwrite(hdr, 1, 44, f) != 44) { fclose(f); return -1; }
    for (size_t i = 0; i < n_samples; ++i) {
        float v = pcm[i];
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        int16_t s = (int16_t)(v * 32767.0f);
        uint8_t b[2];
        wr_u16(b, (uint16_t)s);
        if (fwrite(b, 1, 2, f) != 2) { fclose(f); return -1; }
    }
    fclose(f);
    return 0;
}

static void print_usage(void) {
    fprintf(stderr,
        "vocal-cues %s (zero-ORT freestanding C99 CLI)\n"
        "Usage:\n"
        "  vocal-cues [--model path.vcbin] [--json] [--filter-wav out.wav] <input.wav>\n"
        "  vocal-cues [--model path.vcbin] --bench\n",
        vc_version());
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *input_wav = NULL;
    const char *filter_wav = NULL;
    int json_mode = 0;
    int bench_mode = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--filter-wav") == 0 && i + 1 < argc) {
            filter_wav = argv[++i];
        } else if (strcmp(argv[i], "--json") == 0) {
            json_mode = 1;
        } else if (strcmp(argv[i], "--bench") == 0) {
            bench_mode = 1;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage();
            return 0;
        } else if (argv[i][0] != '-') {
            input_wav = argv[i];
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage();
            return 2;
        }
    }

    vc_model_t *model = NULL;
    if (model_path) {
        model = vc_model_init_from_file(model_path);
    } else {
#ifdef VC_EMBED_WEIGHTS_HEADER
        model = vc_model_init_from_buffer_nocopy(vc_embedded_weights, sizeof(vc_embedded_weights));
#else
        fprintf(stderr, "Error: no embedded weights; pass --model path.vcbin\n");
        return 2;
#endif
    }
    if (!model) {
        fprintf(stderr, "Error: failed to initialize vocal-cues model\n");
        return 1;
    }

    if (bench_mode) {
        vc_detector_t *det = vc_detector_create(model, NULL);
        vc_detector_t *dets4[4] = {NULL, NULL, NULL, NULL};
        int ok = (det != NULL);
        for (int k = 0; k < 4; ++k) {
            dets4[k] = vc_detector_create(model, NULL);
            if (!dets4[k]) ok = 0;
        }
        if (!ok) {
            fprintf(stderr, "Error: OOM creating benchmark detectors\n");
            for (int k = 0; k < 4; ++k) vc_detector_destroy(dets4[k]);
            vc_detector_destroy(det);
            vc_model_free(model);
            return 1;
        }
        float pcm[VC_CHUNK_SAMPLES];
        for (int i = 0; i < VC_CHUNK_SAMPLES; ++i) pcm[i] = 0.05f * (float)((i % 17) - 8) / 8.0f;
        float vads4[4] = {0.9f, 0.9f, 0.9f, 0.9f};
        vc_gate_result_t g, gs4[4];
        for (int i = 0; i < 200; ++i) {
            vc_detector_accept_waveform(det, VC_SAMPLE_RATE, pcm, VC_CHUNK_SAMPLES);
            vc_detector_step(det, 0.9f, &g);
            for (int k = 0; k < 4; ++k) vc_detector_accept_waveform(dets4[k], VC_SAMPLE_RATE, pcm, VC_CHUNK_SAMPLES);
            vc_detector_step_batch(dets4, 4, vads4, gs4, NULL);
        }
        const int N = 2000;
        double t0 = now_ms();
        for (int i = 0; i < N; ++i) {
            vc_detector_accept_waveform(det, VC_SAMPLE_RATE, pcm, VC_CHUNK_SAMPLES);
            vc_detector_step(det, 0.9f, &g);
        }
        double ms_per_frame = (now_ms() - t0) / (double)N;
        const int NB = 1000;
        double t1 = now_ms();
        for (int i = 0; i < NB; ++i) {
            for (int k = 0; k < 4; ++k) vc_detector_accept_waveform(dets4[k], VC_SAMPLE_RATE, pcm, VC_CHUNK_SAMPLES);
            vc_detector_step_batch(dets4, 4, vads4, gs4, NULL);
        }
        double batch_ms = (now_ms() - t1) / (double)(NB * 4);
        printf("{\"version\":\"%s\",\"dtype\":%d,\"stream_bytes\":%zu,\"ms_per_20ms\":%.4f,\"rt_x\":%.1f,\"batch_b4_ms_per_20ms\":%.4f,\"batch_b4_rt_x\":%.1f}\n",
               vc_version(), vc_model_dtype(model), vc_model_stream_bytes(model),
               ms_per_frame, (ms_per_frame > 0.0 ? 20.0 / ms_per_frame : 0.0),
               batch_ms, (batch_ms > 0.0 ? 20.0 / batch_ms : 0.0));
        for (int k = 0; k < 4; ++k) vc_detector_destroy(dets4[k]);
        vc_detector_destroy(det);
        vc_model_free(model);
        return 0;
    }

    if (!input_wav) {
        print_usage();
        vc_model_free(model);
        return 2;
    }

    int32_t sr = 0;
    size_t n_samples = 0;
    float *pcm = read_wav_mono(input_wav, &sr, &n_samples);
    if (!pcm) {
        fprintf(stderr, "Error: cannot read WAV file '%s'\n", input_wav);
        vc_model_free(model);
        return 1;
    }

    vc_detector_t *det = vc_detector_create(model, NULL);
    if (!det) { free(pcm); vc_model_free(model); return 1; }

    double t0 = now_ms();
    vc_detector_accept_waveform(det, sr, pcm, (int32_t)n_samples);
    int32_t total_frames = 0, allowed_frames = 0, suppressed_frames = 0;
    int32_t cue_counts[VC_N_CLASSES];
    float cue_peaks[VC_N_CLASSES];
    memset(cue_counts, 0, sizeof(cue_counts));
    memset(cue_peaks, 0, sizeof(cue_peaks));
    float max_sp = 0.0f;

    vc_event_t ev;
    int32_t frame_idx = 0;
    while (vc_detector_is_ready(det) > 0) {
        /* Compute lightweight 20 ms frame RMS as energy VAD proxy for standalone CLI */
        double e = 0.0;
        size_t s0 = (size_t)((double)frame_idx * 0.02 * (double)sr);
        size_t s1 = (size_t)((double)(frame_idx + 1) * 0.02 * (double)sr);
        if (s1 > n_samples) s1 = n_samples;
        for (size_t k = s0; k < s1; ++k) e += (double)pcm[k] * (double)pcm[k];
        float rms = (s1 > s0) ? (float)sqrt(e / (double)(s1 - s0)) : 0.0f;
        float vad_p = (rms >= 0.008f) ? 1.0f : 0.0f;
        if (vc_detector_step_event(det, vad_p, &ev) <= 0) break;
        frame_idx++;
        total_frames++;
        if (ev.gate.speech_prob > max_sp) max_sp = ev.gate.speech_prob;
        for (int c = 0; c < VC_N_CLASSES; ++c) {
            if (ev.gate.cue_probs[c] > cue_peaks[c]) cue_peaks[c] = ev.gate.cue_probs[c];
        }
        if (ev.gate.allow_barge_in) {
            allowed_frames++;
        } else {
            suppressed_frames++;
            if (ev.gate.suppressing_class >= 0 && ev.gate.suppressing_class < VC_N_CLASSES) {
                cue_counts[ev.gate.suppressing_class]++;
            }
        }
        if (!json_mode && ev.type != VC_EVENT_NONE) {
            if (ev.type == VC_EVENT_SPEECH_START) {
                printf("[%6.2fs] SPEECH_START   (speech=%.2f)\n", ev.timestamp_sec, ev.gate.speech_prob);
            } else if (ev.type == VC_EVENT_SPEECH_END) {
                printf("[%6.2fs] SPEECH_END\n", ev.timestamp_sec);
            } else if (ev.type == VC_EVENT_CUE_SUPPRESSED) {
                const char *cname = (ev.gate.suppressing_class < VC_N_CLASSES)
                    ? vc_class_name(ev.gate.suppressing_class) : "non_speech";
                printf("[%6.2fs] SUPPRESSED     (%s=%.2f, speech=%.2f)\n",
                       ev.timestamp_sec, cname, ev.gate.suppressing_prob, ev.gate.speech_prob);
            }
        }
    }
    double infer_ms = now_ms() - t0;
    double dur_s = (double)total_frames * 0.02;

    if (filter_wav) {
        size_t est_16k = (size_t)((double)n_samples * 16000.0 / (double)sr) + 640u;
        float *clean = (float *)calloc(est_16k, sizeof(float));
        vc_asr_decision_t dec;
        size_t out_n = vc_filter_pcm_for_asr(model, NULL, NULL, sr, pcm, n_samples, clean, &dec);
        if (write_wav_pcm16(filter_wav, clean, out_n, VC_SAMPLE_RATE) != 0) {
            fprintf(stderr, "Error: failed writing '%s'\n", filter_wav);
        }
        free(clean);
    }

    if (json_mode) {
        fputs("{\"file\":", stdout);
        print_json_string(input_wav);
        printf(",\"duration_s\":%.2f,\"frames\":%d,\"allowed_frames\":%d,"
               "\"suppressed_frames\":%d,\"max_speech_prob\":%.4f,\"infer_ms\":%.3f,\"rt_x\":%.1f,"
               "\"cue_peaks\":{",
               dur_s, total_frames, allowed_frames, suppressed_frames,
               max_sp, infer_ms, (infer_ms > 0.0 ? (dur_s * 1000.0 / infer_ms) : 0.0));
        for (int c = 0; c < VC_N_CLASSES; ++c) {
            printf("%s\"%s\":%.4f", (c ? "," : ""), vc_class_name(c), cue_peaks[c]);
        }
        printf("}}\n");
    } else {
        printf("Summary: %.2fs (%d frames) | allowed=%d suppressed=%d | infer=%.2fms (%.1fx RT)\n",
               dur_s, total_frames, allowed_frames, suppressed_frames,
               infer_ms, (infer_ms > 0.0 ? (dur_s * 1000.0 / infer_ms) : 0.0));
    }

    vc_detector_destroy(det);
    free(pcm);
    vc_model_free(model);
    return 0;
}

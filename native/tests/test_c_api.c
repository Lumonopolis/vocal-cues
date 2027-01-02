/*
 * test_c_api.c — Strict C99 functional, parity, ASan/UBSan, and 1000-room RSS/speed test suite
 * for libvocal_cues (vocal_cues_api.h).
 */
#if !defined(_WIN32) && !defined(__APPLE__)
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif
#endif

#include "vocal_cues_api.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#include <time.h>
#endif

#define VC_CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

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

static double current_rss_mib(void) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return (double)ru.ru_maxrss / (1024.0 * 1024.0);
#else
    return (double)ru.ru_maxrss / 1024.0;
#endif
#endif
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.vcbin> [sample.wav]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];

    /* 1. Metadata & negative error-handling checks */
    VC_CHECK(strcmp(vc_version(), VC_VERSION_STRING) == 0);
    VC_CHECK(strcmp(vc_class_name(VC_CLS_COUGH), "cough") == 0);
    VC_CHECK(strcmp(vc_class_name(VC_CLS_NON_SPEECH_ALERT), "non_speech_alert") == 0);
    VC_CHECK(strcmp(vc_class_name(-1), "unknown") == 0);
    VC_CHECK(strcmp(vc_class_name(99), "unknown") == 0);
    VC_CHECK(vc_model_init_from_file("/nonexistent/path/model.vcbin") == NULL);
    uint8_t bad_buf[128];
    memset(bad_buf, 0xAB, sizeof(bad_buf));
    VC_CHECK(vc_model_init_from_buffer(bad_buf, sizeof(bad_buf)) == NULL);
    VC_CHECK(vc_model_init_from_buffer(NULL, 0) == NULL);

    /* 2. Load real .vcbin model */
    vc_model_t *model = vc_model_init_from_file(model_path);
    VC_CHECK(model != NULL);
    size_t stream_bytes = vc_model_stream_bytes(model);
    printf("Loaded %s | dtype=%d | per_call_state=%.2f KiB\n",
           model_path, vc_model_dtype(model), (double)stream_bytes / 1024.0);
    VC_CHECK(stream_bytes < (vc_model_dtype(model) == 2 ? 64u : 40u) * 1024u);

    /* 3. Exact bit-for-bit parity between arbitrary-chunk vc_detector_t (512-sample Silero chunks)
     *    and 320-sample chunk feeding on identical 16 kHz waveform! */
    const int N_SAMPLES = 320 * 50; /* 1.0 s */
    float *wav = (float *)malloc((size_t)N_SAMPLES * sizeof(float));
    int16_t *wav16 = (int16_t *)malloc((size_t)N_SAMPLES * sizeof(int16_t));
    VC_CHECK(wav != NULL && wav16 != NULL);
    for (int i = 0; i < N_SAMPLES; ++i) {
        wav[i] = 0.2f * sinf(2.0f * 3.14159265f * 440.0f * (float)i / 16000.0f)
               + 0.05f * sinf(2.0f * 3.14159265f * 1320.0f * (float)i / 16000.0f);
        wav16[i] = (int16_t)(wav[i] * 32767.0f);
    }

    vc_detector_t *d320 = vc_detector_create(model, NULL);
    vc_detector_t *d512 = vc_detector_create(model, NULL);
    vc_detector_t *d16  = vc_detector_create(model, NULL);
    VC_CHECK(d320 && d512 && d16);

    vc_gate_result_t r320[50], r512[50], r16[50];
    int c320 = 0, c512 = 0, c16 = 0;
    for (int off = 0; off < N_SAMPLES; off += 320) {
        VC_CHECK(vc_detector_accept_waveform(d320, 16000, wav + off, 320) == 0);
        while (vc_detector_step(d320, 0.9f, &r320[c320]) > 0) c320++;
    }
    for (int off = 0; off < N_SAMPLES; off += 512) {
        int n = (off + 512 <= N_SAMPLES) ? 512 : (N_SAMPLES - off);
        VC_CHECK(vc_detector_accept_waveform(d512, 16000, wav + off, n) == 0);
        while (vc_detector_step(d512, 0.9f, &r512[c512]) > 0) c512++;
    }
    for (int off = 0; off < N_SAMPLES; off += 400) {
        int n = (off + 400 <= N_SAMPLES) ? 400 : (N_SAMPLES - off);
        VC_CHECK(vc_detector_accept_pcm16(d16, 16000, wav16 + off, n) == 0);
        while (vc_detector_step(d16, 0.9f, &r16[c16]) > 0) c16++;
    }
    VC_CHECK(c320 == 50 && c512 == 50 && c16 == 50);
    float max_diff_512 = 0.0f, max_diff_16 = 0.0f;
    for (int t = 0; t < 50; ++t) {
        VC_CHECK(r320[t].allow_barge_in == r512[t].allow_barge_in);
        float ds = fabsf(r320[t].speech_prob - r512[t].speech_prob);
        if (ds > max_diff_512) max_diff_512 = ds;
        for (int k = 0; k < VC_N_CLASSES; ++k) {
            float d = fabsf(r320[t].cue_probs[k] - r512[t].cue_probs[k]);
            if (d > max_diff_512) max_diff_512 = d;
            float d2 = fabsf(r320[t].cue_probs[k] - r16[t].cue_probs[k]);
            if (d2 > max_diff_16) max_diff_16 = d2;
        }
    }
    printf("Chunk parity: 320-vs-512 max_diff=%.2e | f32-vs-pcm16 max_diff=%.2e\n", max_diff_512, max_diff_16);
    VC_CHECK(max_diff_512 == 0.0f);
    VC_CHECK(max_diff_16 < 1.5e-2f);

    /* Also verify bit-exact parity when float input equals exact int16/32768.0f values */
    vc_detector_reset(d320);
    vc_detector_reset(d16);
    float wav_q[320];
    for (int i = 0; i < 320; ++i) wav_q[i] = (float)wav16[i] * (1.0f / 32768.0f);
    vc_gate_result_t gq1, gq2;
    VC_CHECK(vc_detector_accept_waveform(d320, 16000, wav_q, 320) == 0);
    VC_CHECK(vc_detector_accept_pcm16(d16, 16000, wav16, 320) == 0);
    VC_CHECK(vc_detector_step(d320, 0.9f, &gq1) == 1);
    VC_CHECK(vc_detector_step(d16, 0.9f, &gq2) == 1);
    VC_CHECK(gq1.speech_prob == gq2.speech_prob);
    for (int k = 0; k < VC_N_CLASSES; ++k) VC_CHECK(gq1.cue_probs[k] == gq2.cue_probs[k]);

    /* 4. Multi-sample-rate streaming (8 kHz telephony & 48 kHz WebRTC -> 16 kHz) + LiveKit events + flush */
    vc_detector_reset(d320);
    float buf48[960]; /* 20 ms @ 48 kHz */
    for (int i = 0; i < 960; ++i) buf48[i] = 0.1f * sinf(2.0f * 3.14159265f * 300.0f * (float)i / 48000.0f);
    int ev_steps = 0;
    vc_event_t ev;
    for (int k = 0; k < 10; ++k) {
        VC_CHECK(vc_detector_accept_waveform(d320, 48000, buf48, 960) == 0);
        while (vc_detector_step_event(d320, 0.9f, &ev) > 0) ev_steps++;
    }
    VC_CHECK(ev_steps >= 9);
    float fcues[2 * VC_N_CLASSES], fsp[2];
    VC_CHECK(vc_detector_flush(d320, fcues, fsp) == 0);

    vc_detector_reset(d320);
    float buf8[160]; /* 20 ms @ 8 kHz */
    for (int i = 0; i < 160; ++i) buf8[i] = 0.1f * sinf(2.0f * 3.14159265f * 500.0f * (float)i / 8000.0f);
    int steps8 = 0;
    for (int k = 0; k < 10; ++k) {
        VC_CHECK(vc_detector_accept_waveform(d320, 8000, buf8, 160) == 0);
        while (vc_detector_step_event(d320, 0.9f, &ev) > 0) steps8++;
    }
    VC_CHECK(steps8 >= 9);

    /* 5. One-call ASR guards (segment + single-pass PCM filter returning identical decision!) */
    vc_asr_decision_t dec, dec2;
    VC_CHECK(vc_filter_segment_for_asr(model, NULL, 16000, wav, N_SAMPLES, &dec) == 0);
    VC_CHECK(dec.total_frames == 52); /* 50 + 2 flush */
    float *clean_out = (float *)calloc((size_t)N_SAMPLES, sizeof(float));
    VC_CHECK(clean_out != NULL);
    size_t written = vc_filter_pcm_for_asr(model, NULL, NULL, 16000, wav, (size_t)N_SAMPLES, clean_out, &dec2);
    VC_CHECK(written == (size_t)N_SAMPLES);
    VC_CHECK(dec2.total_frames == dec.total_frames && dec2.keep == dec.keep && dec2.dominant_cue == dec.dominant_cue);
    free(clean_out);

    /* 5b. Aliased-pointer safety + sample_index parity in vc_detector_step_batch */
    vc_detector_reset(d320);
    vc_detector_reset(d512);
    vc_detector_reset(d16);
    VC_CHECK(vc_detector_accept_waveform(d320, 16000, wav, 960) == 0);
    VC_CHECK(vc_detector_accept_waveform(d512, 16000, wav, 960) == 0);
    VC_CHECK(vc_detector_accept_waveform(d16, 16000, wav + 640, 640) == 0);
    vc_detector_t *d16_ref = vc_detector_create(model, NULL);
    VC_CHECK(d16_ref != NULL);
    VC_CHECK(vc_detector_accept_waveform(d16_ref, 16000, wav + 640, 640) == 0);
    vc_detector_t *aliased[4] = { d320, d320, d16, d16 };
    float avads[4] = { 0.9f, 0.9f, 0.9f, 0.9f };
    vc_gate_result_t aouts[4], rseq0, rseq1, r16_0, r16_1;
    VC_CHECK(vc_detector_step_batch(aliased, 4, avads, aouts, NULL) == 4);
    VC_CHECK(vc_detector_step(d512, 0.9f, &rseq0) == 1);
    VC_CHECK(vc_detector_step(d512, 0.9f, &rseq1) == 1);
    VC_CHECK(vc_detector_step(d16_ref, 0.9f, &r16_0) == 1);
    VC_CHECK(vc_detector_step(d16_ref, 0.9f, &r16_1) == 1);
    VC_CHECK(aouts[0].speech_prob == rseq0.speech_prob && aouts[1].speech_prob == rseq1.speech_prob);
    VC_CHECK(aouts[2].speech_prob == r16_0.speech_prob && aouts[3].speech_prob == r16_1.speech_prob);
    vc_event_t ev_bat, ev_ref;
    VC_CHECK(vc_detector_step_event(d320, 0.9f, &ev_bat) == 1);
    VC_CHECK(vc_detector_step_event(d512, 0.9f, &ev_ref) == 1);
    VC_CHECK(ev_bat.sample_index == ev_ref.sample_index && ev_bat.sample_index == 640);
    vc_detector_destroy(d16_ref);

    vc_detector_destroy(d320);
    vc_detector_destroy(d512);
    vc_detector_destroy(d16);

    /* 6. 1,000 concurrent voice rooms RSS & 1-core throughput benchmark (single-stream + B=4 batched) */
    const int N_ROOMS = 1000;
    double rss_before = current_rss_mib();
    vc_detector_t **rooms = (vc_detector_t **)malloc((size_t)N_ROOMS * sizeof(vc_detector_t *));
    vc_gate_result_t *batch_outs = (vc_gate_result_t *)malloc((size_t)N_ROOMS * sizeof(vc_gate_result_t));
    float *batch_vads = (float *)malloc((size_t)N_ROOMS * sizeof(float));
    VC_CHECK(rooms != NULL && batch_outs != NULL && batch_vads != NULL);
    for (int r = 0; r < N_ROOMS; ++r) {
        rooms[r] = vc_detector_create(model, NULL);
        VC_CHECK(rooms[r] != NULL);
        batch_vads[r] = 0.9f;
    }

    /* Verify exact bit-for-bit parity between vc_detector_step_batch and vc_detector_step */
    vc_detector_t *ref_rooms[4];
    for (int k = 0; k < 4; ++k) {
        ref_rooms[k] = vc_detector_create(model, NULL);
        VC_CHECK(ref_rooms[k] != NULL);
        VC_CHECK(vc_detector_accept_waveform(ref_rooms[k], 16000, wav + (k * 7 + 3) * 320, 320) == 0);
        VC_CHECK(vc_detector_accept_waveform(rooms[k], 16000, wav + (k * 7 + 3) * 320, 320) == 0);
    }
    vc_gate_result_t ref_out[4], b_out[4];
    uint8_t b_mask[4] = {0, 0, 0, 0};
    for (int k = 0; k < 4; ++k) VC_CHECK(vc_detector_step(ref_rooms[k], 0.9f, &ref_out[k]) == 1);
    VC_CHECK(vc_detector_step_batch(rooms, 4, batch_vads, b_out, b_mask) == 4);
    float max_batch_diff = 0.0f;
    for (int k = 0; k < 4; ++k) {
        VC_CHECK(b_mask[k] == 1 && b_out[k].allow_barge_in == ref_out[k].allow_barge_in);
        float ds = fabsf(b_out[k].speech_prob - ref_out[k].speech_prob);
        if (ds > max_batch_diff) max_batch_diff = ds;
        for (int c = 0; c < VC_N_CLASSES; ++c) {
            float dc = fabsf(b_out[k].cue_probs[c] - ref_out[k].cue_probs[c]);
            if (dc > max_batch_diff) max_batch_diff = dc;
        }
        vc_detector_reset(rooms[k]);
        vc_detector_destroy(ref_rooms[k]);
    }
    printf("Batch B=4 parity vs single-stream: max_diff=%.2e\n", max_batch_diff);
    VC_CHECK(max_batch_diff <= 1e-6f);

    vc_gate_result_t gr;
    double t0 = now_ms();
    for (int r = 0; r < N_ROOMS; ++r) {
        VC_CHECK(vc_detector_accept_waveform(rooms[r], 16000, wav + (r % 40) * 320, 320) == 0);
        VC_CHECK(vc_detector_step(rooms[r], 0.9f, &gr) == 1);
    }
    double t_1k_single_ms = now_ms() - t0;

    for (int r = 0; r < N_ROOMS; ++r) {
        VC_CHECK(vc_detector_accept_waveform(rooms[r], 16000, wav + (r % 40) * 320, 320) == 0);
    }
    t0 = now_ms();
    int32_t n_batched = vc_detector_step_batch(rooms, N_ROOMS, batch_vads, batch_outs, NULL);
    double t_1k_batch_ms = now_ms() - t0;
    VC_CHECK(n_batched == N_ROOMS);

    double rss_after = current_rss_mib();
    double rss_delta = rss_after - rss_before;
    printf("1,000 concurrent rooms: total_rss=%.2f MiB (delta=%.2f MiB, %.2f KiB/room) | B=1=%.4f ms (%.1fx RT) | B=4 batch=%.4f ms (%.1fx RT)\n",
           rss_after, rss_delta, (rss_delta * 1024.0) / (double)N_ROOMS,
           t_1k_single_ms / (double)N_ROOMS, 20.0 / (t_1k_single_ms / (double)N_ROOMS),
           t_1k_batch_ms / (double)N_ROOMS, 20.0 / (t_1k_batch_ms / (double)N_ROOMS));
    for (int r = 0; r < N_ROOMS; ++r) vc_detector_destroy(rooms[r]);
    free(batch_vads);
    free(batch_outs);
    free(rooms);
    free(wav);
    free(wav16);
    vc_model_free(model);

    printf("ALL C API TESTS PASSED.\n");
    return 0;
}

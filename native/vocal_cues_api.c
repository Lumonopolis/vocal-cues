/*
 * vocal_cues_api.c — Host C99 SDK layer over freestanding vocal_cues.c.
 * Zero external dependencies beyond ISO C99 libc.
 * Apache-2.0 — Lumonopolis / vocal-cues
 */

#include "vocal_cues_api.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const VC_CLASS_NAMES[VC_N_CLASSES] = {
    "laughter",
    "sigh",
    "cough",
    "throat_clearing",
    "sneeze",
    "sniff",
    "breathing",
    "music_singing",
    "crying_sobbing",
    "non_speech_alert",
};

/* 64-byte aligned heap allocation (portable ISO C99, works on macOS/Linux/Windows). */
static void *vc_alloc_aligned(size_t alignment, size_t size) {
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    size_t total = size + alignment + sizeof(void *);
    void *raw = malloc(total);
    if (!raw) return NULL;
    uintptr_t addr = (uintptr_t)raw + sizeof(void *);
    uintptr_t aligned = (addr + (alignment - 1u)) & ~(uintptr_t)(alignment - 1u);
    ((void **)aligned)[-1] = raw;
    return (void *)aligned;
}

static void vc_free_aligned(void *ptr) {
    if (!ptr) return;
    void *raw = ((void **)ptr)[-1];
    free(raw);
}

struct vc_model {
    vc_weights_t *weights;
    void *owned_blob;
    size_t blob_len;
};

/* Compact per-call detector: kernel stream + 1-second circular 16 kHz PCM accumulator (~4 KiB). */
#define VC_RING_CAP 1024 /* power-of-2 ring >= 3x 320 samples (64 ms) */

struct vc_detector {
    const vc_model_t *model;
    vc_stream_t *stream;
    /* Circular 16 kHz PCM queue (supports arbitrary chunk sizes & resampled streams) */
    float *ring;
    size_t ring_cap;
    size_t ring_head;
    size_t ring_len;
    /* Streaming linear resampler state (used only when sample_rate != 16000) */
    double rs_pos;
    float rs_prev;
    int32_t rs_has_prev;
    int32_t rs_last_sr;
    /* LiveKit-style event tracker */
    int64_t sample_index;
    int32_t speaking;
    int32_t speech_run_frames;
    int32_t silence_run_frames;
    int32_t last_suppressed;
};

const char *vc_version(void) {
    return VC_VERSION_STRING;
}

const char *vc_class_name(int32_t class_id) {
    if (class_id < 0 || class_id >= VC_N_CLASSES) return "unknown";
    return VC_CLASS_NAMES[class_id];
}

void vc_asr_config_default(vc_asr_config_t *cfg) {
    if (!cfg) return;
    cfg->suppress_mask = (1u << VC_N_CLASSES) - 1u; /* all 10 classes incl. laughter */
    cfg->cue_threshold = 0.25f;
    cfg->speech_threshold = 0.55f;
    cfg->speech_override_threshold = 0.82f;
    cfg->min_speech_frames = 3;
    cfg->min_speech_ratio = 0.10f;
    cfg->strong_speech_frames = 10;
}

static vc_model_t *vc_model_init_internal(const void *buf, size_t len, int take_copy) {
    if (!buf || len < 64) return NULL;
    vc_model_t *m = (vc_model_t *)calloc(1, sizeof(vc_model_t));
    if (!m) return NULL;
    m->weights = (vc_weights_t *)vc_alloc_aligned(64, vc_weights_size());
    if (!m->weights) {
        free(m);
        return NULL;
    }
    const void *view = buf;
    if (take_copy) {
        m->owned_blob = vc_alloc_aligned(64, len);
        if (!m->owned_blob) {
            vc_free_aligned(m->weights);
            free(m);
            return NULL;
        }
        memcpy(m->owned_blob, buf, len);
        view = m->owned_blob;
    }
    m->blob_len = len;
    if (vc_weights_init(m->weights, view, len) != 0) {
        vc_free_aligned(m->owned_blob);
        vc_free_aligned(m->weights);
        free(m);
        return NULL;
    }
    return m;
}

vc_model_t *vc_model_init_from_buffer(const void *buf, size_t len) {
    return vc_model_init_internal(buf, len, 1);
}

vc_model_t *vc_model_init_from_buffer_nocopy(const void *buf, size_t len) {
    return vc_model_init_internal(buf, len, 0);
}

vc_model_t *vc_model_init_from_file(const char *path) {
    if (!path) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 64 || sz > (64L * 1024L * 1024L)) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    void *blob = vc_alloc_aligned(64, (size_t)sz);
    if (!blob) { fclose(f); return NULL; }
    if (fread(blob, 1, (size_t)sz, f) != (size_t)sz) {
        vc_free_aligned(blob);
        fclose(f);
        return NULL;
    }
    fclose(f);

    vc_model_t *m = (vc_model_t *)calloc(1, sizeof(vc_model_t));
    if (!m) { vc_free_aligned(blob); return NULL; }
    m->weights = (vc_weights_t *)vc_alloc_aligned(64, vc_weights_size());
    if (!m->weights) {
        vc_free_aligned(blob);
        free(m);
        return NULL;
    }
    m->owned_blob = blob;
    m->blob_len = (size_t)sz;
    if (vc_weights_init(m->weights, blob, (size_t)sz) != 0) {
        vc_free_aligned(m->owned_blob);
        vc_free_aligned(m->weights);
        free(m);
        return NULL;
    }
    return m;
}

void vc_model_free(vc_model_t *model) {
    if (!model) return;
    vc_free_aligned(model->owned_blob);
    vc_free_aligned(model->weights);
    free(model);
}

size_t vc_model_stream_bytes(const vc_model_t *model) {
    if (!model || !model->weights) return 0;
    return vc_stream_size(model->weights) + sizeof(vc_detector_t) + VC_RING_CAP * sizeof(float);
}

int32_t vc_model_dtype(const vc_model_t *model) {
    if (!model || !model->weights) return 0;
    return (int32_t)model->weights->dtype;
}

vc_detector_t *vc_detector_create(const vc_model_t *model, const vc_gate_config_t *cfg) {
    if (!model || !model->weights) return NULL;
    vc_detector_t *det = (vc_detector_t *)calloc(1, sizeof(vc_detector_t));
    if (!det) return NULL;
    det->model = model;
    det->stream = (vc_stream_t *)vc_alloc_aligned(64, vc_stream_size(model->weights));
    det->ring = (float *)malloc(VC_RING_CAP * sizeof(float));
    if (!det->stream || !det->ring) {
        vc_free_aligned(det->stream);
        free(det->ring);
        free(det);
        return NULL;
    }
    det->ring_cap = VC_RING_CAP;
    if (vc_stream_init(det->stream, model->weights, cfg) != 0) {
        vc_free_aligned(det->stream);
        free(det->ring);
        free(det);
        return NULL;
    }
    return det;
}

void vc_detector_destroy(vc_detector_t *det) {
    if (!det) return;
    vc_free_aligned(det->stream);
    free(det->ring);
    free(det);
}

void vc_detector_reset(vc_detector_t *det) {
    if (!det) return;
    vc_stream_reset(det->stream);
    det->ring_head = 0;
    det->ring_len = 0;
    det->rs_pos = 0.0;
    det->rs_prev = 0.0f;
    det->rs_has_prev = 0;
    det->rs_last_sr = 0;
    det->sample_index = 0;
    det->speaking = 0;
    det->speech_run_frames = 0;
    det->silence_run_frames = 0;
    det->last_suppressed = 0;
}

static int32_t vc_ring_ensure(vc_detector_t *det, size_t extra) {
    if (det->ring_len + extra <= det->ring_cap) return 0;
    size_t new_cap = det->ring_cap;
    while (new_cap < det->ring_len + extra) new_cap *= 2u;
    float *nb = (float *)malloc(new_cap * sizeof(float));
    if (!nb) return -1;
    size_t first = det->ring_cap - det->ring_head;
    if (first > det->ring_len) first = det->ring_len;
    memcpy(nb, det->ring + det->ring_head, first * sizeof(float));
    if (det->ring_len > first) {
        memcpy(nb + first, det->ring, (det->ring_len - first) * sizeof(float));
    }
    free(det->ring);
    det->ring = nb;
    det->ring_cap = new_cap;
    det->ring_head = 0;
    return 0;
}

static inline void vc_ring_push(vc_detector_t *det, float v) {
    size_t tail = (det->ring_head + det->ring_len) & (det->ring_cap - 1u);
    det->ring[tail] = v;
    det->ring_len++;
}

int32_t vc_detector_accept_waveform(
    vc_detector_t *det,
    int32_t sample_rate,
    const float *samples,
    int32_t n_samples
) {
    if (!det || sample_rate <= 0 || n_samples < 0) return -1;
    if (n_samples == 0) return 0;
    if (!samples) return -1;

    if (sample_rate == VC_SAMPLE_RATE) {
        if (vc_ring_ensure(det, (size_t)n_samples) != 0) return -2;
        for (int32_t i = 0; i < n_samples; ++i) {
            vc_ring_push(det, samples[i]);
        }
        return 0;
    }

    /* Streaming linear resampler from arbitrary sample_rate -> 16 kHz */
    if (det->rs_last_sr != sample_rate) {
        det->rs_pos = 0.0;
        det->rs_has_prev = 0;
        det->rs_last_sr = sample_rate;
    }
    double ratio = (double)sample_rate / (double)VC_SAMPLE_RATE;
    size_t est_out = (size_t)((double)n_samples / ratio) + 8u;
    if (vc_ring_ensure(det, est_out) != 0) return -2;

    double pos = det->rs_pos;
    while (pos < (double)(n_samples - 1)) {
        int32_t idx = (int32_t)floor(pos);
        float frac = (float)(pos - (double)idx);
        float s0 = (idx < 0) ? (det->rs_has_prev ? det->rs_prev : samples[0]) : samples[idx];
        float s1 = samples[idx + 1];
        vc_ring_push(det, s0 + frac * (s1 - s0));
        pos += ratio;
    }
    det->rs_prev = samples[n_samples - 1];
    det->rs_has_prev = 1;
    det->rs_pos = pos - (double)n_samples;
    return 0;
}

int32_t vc_detector_accept_pcm16(
    vc_detector_t *det,
    int32_t sample_rate,
    const int16_t *samples,
    int32_t n_samples
) {
    if (!det || sample_rate <= 0 || n_samples < 0) return -1;
    if (n_samples == 0) return 0;
    if (!samples) return -1;

    float tmp[512];
    int32_t off = 0;
    while (off < n_samples) {
        int32_t chunk = n_samples - off;
        if (chunk > 512) chunk = 512;
        for (int32_t i = 0; i < chunk; ++i) {
            tmp[i] = (float)samples[off + i] * (1.0f / 32768.0f);
        }
        int32_t rc = vc_detector_accept_waveform(det, sample_rate, tmp, chunk);
        if (rc != 0) return rc;
        off += chunk;
    }
    return 0;
}

int32_t vc_detector_is_ready(const vc_detector_t *det) {
    if (!det) return 0;
    return (int32_t)(det->ring_len / VC_CHUNK_SAMPLES);
}

static void vc_ring_pop320(vc_detector_t *det, float out320[VC_CHUNK_SAMPLES]) {
    size_t first = det->ring_cap - det->ring_head;
    if (first >= VC_CHUNK_SAMPLES) {
        memcpy(out320, det->ring + det->ring_head, VC_CHUNK_SAMPLES * sizeof(float));
        det->ring_head = (det->ring_head + VC_CHUNK_SAMPLES) & (det->ring_cap - 1u);
    } else {
        memcpy(out320, det->ring + det->ring_head, first * sizeof(float));
        memcpy(out320 + first, det->ring, (VC_CHUNK_SAMPLES - first) * sizeof(float));
        det->ring_head = VC_CHUNK_SAMPLES - first;
    }
    det->ring_len -= VC_CHUNK_SAMPLES;
}

int32_t vc_detector_step(vc_detector_t *det, float vad_prob, vc_gate_result_t *out) {
    if (!det || !out) return -1;
    if (det->ring_len < VC_CHUNK_SAMPLES) return 0;
    float pcm320[VC_CHUNK_SAMPLES];
    vc_ring_pop320(det, pcm320);
    vc_stream_step_gate(det->stream, pcm320, vad_prob, out);
    det->sample_index += VC_CHUNK_SAMPLES;
    return 1;
}

int32_t vc_detector_step_event(vc_detector_t *det, float vad_prob, vc_event_t *out_event) {
    if (!det || !out_event) return -1;
    vc_gate_result_t g;
    int32_t stepped = vc_detector_step(det, vad_prob, &g);
    if (stepped <= 0) return stepped;

    int64_t frame_sample = det->sample_index - VC_CHUNK_SAMPLES;
    vc_event_type_t ev_type = VC_EVENT_NONE;

    if (g.allow_barge_in) {
        det->speech_run_frames++;
        det->silence_run_frames = 0;
        det->last_suppressed = 0;
        if (!det->speaking) {
            det->speaking = 1;
            ev_type = VC_EVENT_SPEECH_START;
        }
    } else {
        det->silence_run_frames++;
        if (det->speaking && det->silence_run_frames >= 8) {
            det->speaking = 0;
            det->speech_run_frames = 0;
            ev_type = VC_EVENT_SPEECH_END;
        } else if (g.suppressing_class >= 0 && !det->last_suppressed) {
            det->last_suppressed = 1;
            ev_type = VC_EVENT_CUE_SUPPRESSED;
        } else if (g.suppressing_class < 0) {
            det->last_suppressed = 0;
        }
    }

    out_event->type = ev_type;
    out_event->sample_index = frame_sample;
    out_event->timestamp_sec = (double)frame_sample / (double)VC_SAMPLE_RATE;
    out_event->speech_duration_sec = (float)det->speech_run_frames * 0.02f;
    out_event->silence_duration_sec = (float)det->silence_run_frames * 0.02f;
    out_event->speaking = det->speaking;
    out_event->gate = g;
    return 1;
}

int32_t vc_detector_flush(vc_detector_t *det, float *cue_probs_2x10, float *speech_probs_2) {
    if (!det || !cue_probs_2x10 || !speech_probs_2) return -1;
    vc_stream_flush(det->stream, cue_probs_2x10, speech_probs_2);
    return 0;
}

int32_t vc_filter_segment_for_asr(
    const vc_model_t *model,
    const vc_asr_config_t *cfg_in,
    int32_t sample_rate,
    const float *samples,
    int32_t n_samples,
    vc_asr_decision_t *out
) {
    if (!model || !out || sample_rate <= 0 || n_samples < 0 || (n_samples > 0 && !samples)) return -1;
    vc_asr_config_t cfg;
    if (cfg_in) cfg = *cfg_in;
    else vc_asr_config_default(&cfg);

    memset(out, 0, sizeof(*out));
    out->dominant_cue = -1;
    if (n_samples == 0) {
        out->keep = 0;
        return 0;
    }

    vc_detector_t *det = vc_detector_create(model, NULL);
    if (!det) return -2;
    if (vc_detector_accept_waveform(det, sample_rate, samples, n_samples) != 0) {
        vc_detector_destroy(det);
        return -3;
    }
    /* Pad short segments (< 20 ms) with trailing zeros so at least 1 frame evaluates. */
    if (det->ring_len < VC_CHUNK_SAMPLES) {
        float zeros[VC_CHUNK_SAMPLES];
        memset(zeros, 0, sizeof(zeros));
        vc_detector_accept_waveform(det, VC_SAMPLE_RATE, zeros, (int32_t)(VC_CHUNK_SAMPLES - det->ring_len));
    }

    float max_cues[VC_N_CLASSES];
    memset(max_cues, 0, sizeof(max_cues));
    float max_sp = 0.0f;
    int32_t sp_frames = 0;
    int32_t strong_sp_frames = 0;
    int32_t total_frames = 0;
    float pcm320[VC_CHUNK_SAMPLES];
    float cues[VC_N_CLASSES];
    float sp = 0.0f;

    while (det->ring_len >= VC_CHUNK_SAMPLES) {
        vc_ring_pop320(det, pcm320);
        vc_stream_step_pcm(det->stream, pcm320, cues, &sp);
        if (sp > max_sp) max_sp = sp;
        if (cfg.speech_threshold > 0.0f && sp >= cfg.speech_threshold) sp_frames++;
        if (sp >= cfg.speech_override_threshold) strong_sp_frames++;
        for (int c = 0; c < VC_N_CLASSES; ++c) {
            if (cues[c] > max_cues[c]) max_cues[c] = cues[c];
        }
        total_frames++;
    }
    /* Include final 2 lookahead flush frames */
    float flush_cues[2 * VC_N_CLASSES];
    float flush_sp[2];
    vc_stream_flush(det->stream, flush_cues, flush_sp);
    for (int f = 0; f < 2; ++f) {
        if (flush_sp[f] > max_sp) max_sp = flush_sp[f];
        if (cfg.speech_threshold > 0.0f && flush_sp[f] >= cfg.speech_threshold) sp_frames++;
        if (flush_sp[f] >= cfg.speech_override_threshold) strong_sp_frames++;
        for (int c = 0; c < VC_N_CLASSES; ++c) {
            if (flush_cues[f * VC_N_CLASSES + c] > max_cues[c]) {
                max_cues[c] = flush_cues[f * VC_N_CLASSES + c];
            }
        }
        total_frames++;
    }
    vc_detector_destroy(det);

    int32_t dom_cue = -1;
    float dom_prob = 0.0f;
    for (int c = 0; c < VC_N_CLASSES; ++c) {
        out->cue_probs[c] = max_cues[c];
        if ((cfg.suppress_mask & (1u << c)) && max_cues[c] > dom_prob) {
            dom_prob = max_cues[c];
            dom_cue = c;
        }
    }
    float ratio = (total_frames > 0) ? ((float)sp_frames / (float)total_frames) : 0.0f;
    int32_t has_speech = (cfg.speech_threshold <= 0.0f)
        ? 1
        : (sp_frames >= cfg.min_speech_frames && ratio >= cfg.min_speech_ratio);
    int32_t cue_triggered = (dom_cue >= 0 && dom_prob >= cfg.cue_threshold);
    int32_t strong_override = (strong_sp_frames >= cfg.strong_speech_frames);

    out->dominant_cue = dom_cue;
    out->dominant_cue_prob = dom_prob;
    out->max_speech_prob = max_sp;
    out->speech_frame_ratio = ratio;
    out->speech_frames = sp_frames;
    out->total_frames = total_frames;
    out->keep = (has_speech && (!cue_triggered || strong_override)) ? 1 : 0;
    return 0;
}

size_t vc_filter_pcm_for_asr(
    const vc_model_t *model,
    const vc_gate_config_t *gate_cfg,
    const vc_asr_config_t *asr_cfg_in,
    int32_t sample_rate,
    const float *samples,
    size_t n_samples,
    float *out_pcm16k,
    vc_asr_decision_t *out_decision
) {
    if (out_decision) {
        memset(out_decision, 0, sizeof(*out_decision));
        out_decision->dominant_cue = -1;
    }
    if (!model || !samples || sample_rate <= 0 || n_samples == 0) return 0;

    vc_asr_config_t asr_cfg;
    if (asr_cfg_in) asr_cfg = *asr_cfg_in;
    else vc_asr_config_default(&asr_cfg);

    vc_detector_t *det = vc_detector_create(model, gate_cfg);
    if (!det) return 0;
    if (vc_detector_accept_waveform(det, sample_rate, samples, (int32_t)n_samples) != 0) {
        vc_detector_destroy(det);
        return 0;
    }
    if (det->ring_len < VC_CHUNK_SAMPLES) {
        float zeros[VC_CHUNK_SAMPLES];
        memset(zeros, 0, sizeof(zeros));
        vc_detector_accept_waveform(det, VC_SAMPLE_RATE, zeros, (int32_t)(VC_CHUNK_SAMPLES - det->ring_len));
    }

    size_t written = 0;
    float max_cues[VC_N_CLASSES];
    memset(max_cues, 0, sizeof(max_cues));
    float max_sp = 0.0f;
    int32_t sp_frames = 0;
    int32_t strong_sp_frames = 0;
    int32_t total_frames = 0;
    float pcm320[VC_CHUNK_SAMPLES];
    vc_gate_result_t g;

    while (det->ring_len >= VC_CHUNK_SAMPLES) {
        vc_ring_pop320(det, pcm320);
        vc_stream_step_gate(det->stream, pcm320, 1.0f, &g);
        if (out_pcm16k) {
            if (g.allow_barge_in) {
                memcpy(out_pcm16k + written, pcm320, VC_CHUNK_SAMPLES * sizeof(float));
            } else {
                memset(out_pcm16k + written, 0, VC_CHUNK_SAMPLES * sizeof(float));
            }
        }
        written += VC_CHUNK_SAMPLES;
        if (g.speech_prob > max_sp) max_sp = g.speech_prob;
        if (asr_cfg.speech_threshold > 0.0f && g.speech_prob >= asr_cfg.speech_threshold) sp_frames++;
        if (g.speech_prob >= asr_cfg.speech_override_threshold) strong_sp_frames++;
        for (int c = 0; c < VC_N_CLASSES; ++c) {
            if (g.cue_probs[c] > max_cues[c]) max_cues[c] = g.cue_probs[c];
        }
        total_frames++;
    }

    float flush_cues[2 * VC_N_CLASSES];
    float flush_sp[2];
    vc_stream_flush(det->stream, flush_cues, flush_sp);
    for (int f = 0; f < 2; ++f) {
        if (flush_sp[f] > max_sp) max_sp = flush_sp[f];
        if (asr_cfg.speech_threshold > 0.0f && flush_sp[f] >= asr_cfg.speech_threshold) sp_frames++;
        if (flush_sp[f] >= asr_cfg.speech_override_threshold) strong_sp_frames++;
        for (int c = 0; c < VC_N_CLASSES; ++c) {
            if (flush_cues[f * VC_N_CLASSES + c] > max_cues[c]) {
                max_cues[c] = flush_cues[f * VC_N_CLASSES + c];
            }
        }
        total_frames++;
    }
    vc_detector_destroy(det);

    if (out_decision) {
        int32_t dom_cue = -1;
        float dom_prob = 0.0f;
        for (int c = 0; c < VC_N_CLASSES; ++c) {
            out_decision->cue_probs[c] = max_cues[c];
            if ((asr_cfg.suppress_mask & (1u << c)) && max_cues[c] > dom_prob) {
                dom_prob = max_cues[c];
                dom_cue = c;
            }
        }
        float ratio = (total_frames > 0) ? ((float)sp_frames / (float)total_frames) : 0.0f;
        int32_t has_speech = (asr_cfg.speech_threshold <= 0.0f)
            ? 1
            : (sp_frames >= asr_cfg.min_speech_frames && ratio >= asr_cfg.min_speech_ratio);
        int32_t cue_triggered = (dom_cue >= 0 && dom_prob >= asr_cfg.cue_threshold);
        int32_t strong_override = (strong_sp_frames >= asr_cfg.strong_speech_frames);

        out_decision->dominant_cue = dom_cue;
        out_decision->dominant_cue_prob = dom_prob;
        out_decision->max_speech_prob = max_sp;
        out_decision->speech_frame_ratio = ratio;
        out_decision->speech_frames = sp_frames;
        out_decision->total_frames = total_frames;
        out_decision->keep = (has_speech && (!cue_triggered || strong_override)) ? 1 : 0;
    }
    return written;
}

int32_t vc_detector_step_batch(
    vc_detector_t *const *dets,
    int32_t n_dets,
    const float *vad_probs,
    vc_gate_result_t *outs,
    uint8_t *stepped_mask
) {
    if (!dets || n_dets <= 0) return 0;
    int32_t stepped = 0;
    vc_stream_t *s_tile[4];
    float pcm_tile[4][VC_CHUNK_SAMPLES];
    const float *pcm_ptrs[4] = {pcm_tile[0], pcm_tile[1], pcm_tile[2], pcm_tile[3]};
    float vad_tile[4];
    vc_gate_result_t out_tile[4];
    int32_t idx_tile[4];
    int n_tile = 0;

    for (int32_t i = 0; i < n_dets; ++i) {
        if (stepped_mask) stepped_mask[i] = 0;
        vc_detector_t *d = dets[i];
        if (!d || d->ring_len < VC_CHUNK_SAMPLES) continue;
        vc_ring_pop320(d, pcm_tile[n_tile]);
        d->sample_index += VC_CHUNK_SAMPLES;
        s_tile[n_tile] = d->stream;
        vad_tile[n_tile] = vad_probs ? vad_probs[i] : 1.0f;
        idx_tile[n_tile] = i;
        n_tile++;
        if (n_tile == 4) {
            vc_stream_step_batch_gate(s_tile, 4, pcm_ptrs, vad_tile, out_tile);
            for (int k = 0; k < 4; ++k) {
                int32_t orig = idx_tile[k];
                if (outs) outs[orig] = out_tile[k];
                if (stepped_mask) stepped_mask[orig] = 1;
            }
            stepped += 4;
            n_tile = 0;
        }
    }
    if (n_tile > 0) {
        vc_stream_step_batch_gate(s_tile, n_tile, pcm_ptrs, vad_tile, out_tile);
        for (int k = 0; k < n_tile; ++k) {
            int32_t orig = idx_tile[k];
            if (outs) outs[orig] = out_tile[k];
            if (stepped_mask) stepped_mask[orig] = 1;
        }
        stepped += n_tile;
    }
    return stepped;
}

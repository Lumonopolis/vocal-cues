/*
 * vocal_cues_api.h — High-level C99 SDK for libvocal_cues (zero-ORT, zero-Python).
 *
 * Modeled after ggml-org/whisper.cpp (immutable shared model context),
 * k2-fsa/sherpa-onnx c-api.h (AcceptWaveform / IsReady / Step arbitrary-chunk streaming),
 * and livekit/agents VADEvent (START / SUPPRESSED / END streaming events).
 *
 * Thread safety:
 *   - One vc_model_t is immutable after creation and safely shared across 1,000+ concurrent
 *     vc_detector_t voice rooms (~17.6 KiB Q4 / ~31.6 KiB Q8 per stream).
 *   - Each vc_detector_t is single-threaded (no internal locks on the hot audio path).
 *
 * Apache-2.0 — Lumonopolis / vocal-cues
 */

#ifndef VOCAL_CUES_API_H
#define VOCAL_CUES_API_H

#include "vocal_cues.h"

#ifdef __cplusplus
extern "C" {
#endif

#define VC_VERSION_STRING "0.2.2"

/* Opaque immutable model weights (shared across threads / concurrent calls). */
typedef struct vc_model vc_model_t;

/* Opaque per-call streaming detector with arbitrary-chunk & sample-rate accumulator. */
typedef struct vc_detector vc_detector_t;

/* LiveKit-style streaming event types emitted by vc_detector_step_event(). */
typedef enum {
    VC_EVENT_NONE = 0,
    VC_EVENT_SPEECH_START = 1,
    VC_EVENT_CUE_SUPPRESSED = 2,
    VC_EVENT_SPEECH_END = 3
} vc_event_type_t;

typedef struct {
    vc_event_type_t type;
    int64_t sample_index;       /* 16 kHz sample offset of this 20 ms frame */
    double timestamp_sec;       /* sample_index / 16000.0 */
    float speech_duration_sec;  /* active speech run duration */
    float silence_duration_sec; /* active non-speech/silence duration */
    int32_t speaking;           /* 1 if currently in allowed speech state, else 0 */
    vc_gate_result_t gate;      /* full 10-class + speech probabilities & barge-in decision */
} vc_event_t;

/* Segment-level ASR hallucination guard config (mirrors Python VocalCuesSegmentFilter). */
typedef struct {
    uint32_t suppress_mask;           /* bitmask of VC_CLS_*; default: all 10 classes */
    float cue_threshold;              /* default: 0.25 */
    float speech_threshold;           /* default: 0.55; <= 0 disables speech floor */
    float speech_override_threshold;  /* default: 0.82 */
    int32_t min_speech_frames;        /* default: 3 (60 ms) */
    float min_speech_ratio;           /* default: 0.10 */
    int32_t strong_speech_frames;     /* default: 10 (200 ms) */
} vc_asr_config_t;

typedef struct {
    int32_t keep;               /* 1 = pass segment to ASR, 0 = drop non-speech distractor */
    int32_t dominant_cue;       /* -1 = none, 0..9 = VC_CLS_* */
    float dominant_cue_prob;
    float max_speech_prob;
    float speech_frame_ratio;
    int32_t speech_frames;
    int32_t total_frames;
    float cue_probs[VC_N_CLASSES];
} vc_asr_decision_t;

/* --- Metadata & taxonomy --- */
VC_API const char *vc_version(void);
VC_API const char *vc_class_name(int32_t class_id);
VC_API void vc_asr_config_default(vc_asr_config_t *cfg);

/* --- Model lifecycle (whisper.h style: immutable & thread-safe) --- */
VC_API vc_model_t *vc_model_init_from_file(const char *path);
VC_API vc_model_t *vc_model_init_from_buffer(const void *buf, size_t len);
VC_API vc_model_t *vc_model_init_from_buffer_nocopy(const void *buf, size_t len);
VC_API void vc_model_free(vc_model_t *model);
VC_API size_t vc_model_stream_bytes(const vc_model_t *model);
VC_API int32_t vc_model_dtype(const vc_model_t *model);

/* --- Streaming detector (sherpa-onnx c-api.h + LiveKit VADEvent style) --- */
VC_API vc_detector_t *vc_detector_create(const vc_model_t *model, const vc_gate_config_t *cfg);
VC_API void vc_detector_destroy(vc_detector_t *det);
VC_API void vc_detector_reset(vc_detector_t *det);

/*
 * Feed mono PCM in [-1, 1] (or signed int16) of ANY chunk size (10 ms, 20 ms, 32 ms Silero,
 * WebRTC buffers) at ANY sample rate (8 kHz, 16 kHz, 24 kHz, 44.1 kHz, 48 kHz).
 * Returns 0 on success, negative on invalid arguments or OOM.
 */
VC_API int32_t vc_detector_accept_waveform(
    vc_detector_t *det,
    int32_t sample_rate,
    const float *samples,
    int32_t n_samples
);

VC_API int32_t vc_detector_accept_pcm16(
    vc_detector_t *det,
    int32_t sample_rate,
    const int16_t *samples,
    int32_t n_samples
);

/* Returns the number of complete 20 ms (320-sample @ 16 kHz) frames queued and ready. */
VC_API int32_t vc_detector_is_ready(const vc_detector_t *det);

/* Pop one 20 ms frame and run inference + barge-in gate. Returns 1 if stepped, 0 if not ready. */
VC_API int32_t vc_detector_step(vc_detector_t *det, float vad_prob, vc_gate_result_t *out);

/*
 * Single-core multi-room batched step: pops one ready 20 ms frame from each ready detector
 * in dets[0..n_dets-1] and evaluates them together in B=4 weight-sharing tiles (zero heap
 * allocs, bit-exact parity with vc_detector_step). Sets stepped_mask[i] = 1 if dets[i] was
 * ready and stepped (0 otherwise; stepped_mask may be NULL). Returns number of stepped rooms.
 */
VC_API int32_t vc_detector_step_batch(
    vc_detector_t *const *dets,
    int32_t n_dets,
    const float *vad_probs,
    vc_gate_result_t *outs,
    uint8_t *stepped_mask
);

/* Pop one 20 ms frame and emit a LiveKit-style streaming event. Returns 1 if stepped, 0 if not ready. */
VC_API int32_t vc_detector_step_event(vc_detector_t *det, float vad_prob, vc_event_t *out_event);

/* Flush final 2 bounded-lookahead (40 ms) frames at end of stream. */
VC_API int32_t vc_detector_flush(vc_detector_t *det, float *cue_probs_2x10, float *speech_probs_2);

/* --- One-call whisper.cpp / sherpa-onnx offline ASR guards --- */

/* Decide whether a candidate VAD audio segment contains real speech or only non-speech cues. */
VC_API int32_t vc_filter_segment_for_asr(
    const vc_model_t *model,
    const vc_asr_config_t *cfg,
    int32_t sample_rate,
    const float *samples,
    int32_t n_samples,
    vc_asr_decision_t *out
);

/*
 * Single-pass whisper.cpp / offline ASR guard: evaluates segment keep/drop decision AND mutes
 * non-speech cue frames into out_pcm16k in ONE inference pass (zero redundant passes).
 * out_pcm16k may be NULL (decision-only) or alias samples (in-place when sample_rate == 16000).
 * gate_cfg / asr_cfg / out_decision may be NULL (uses locked v0.2.2 defaults).
 * Returns number of 16 kHz samples written to out_pcm16k (or processed if out_pcm16k == NULL).
 */
VC_API size_t vc_filter_pcm_for_asr(
    const vc_model_t *model,
    const vc_gate_config_t *gate_cfg,
    const vc_asr_config_t *asr_cfg,
    int32_t sample_rate,
    const float *samples,
    size_t n_samples,
    float *out_pcm16k,
    vc_asr_decision_t *out_decision
);

#ifdef __cplusplus
}
#endif

#endif /* VOCAL_CUES_API_H */

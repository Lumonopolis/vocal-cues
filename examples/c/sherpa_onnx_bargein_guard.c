/* Guard sherpa-onnx streaming VAD barge-in on arbitrary 32 ms Silero/TEN chunks (< 30 lines). */
#include "sherpa-onnx/c-api/c-api.h"
#include "vocal_cues_api.h"
#include <stdio.h>

int on_mic_chunk(const SherpaOnnxVoiceActivityDetector *vad, vc_detector_t *vc,
                 int32_t sample_rate, const float *samples, int32_t n_samples) {
    SherpaOnnxVoiceActivityDetectorAcceptWaveform(vad, samples, n_samples);
    float vad_prob = SherpaOnnxVoiceActivityDetectorDetected(vad) ? 1.0f : 0.0f;
    vc_detector_accept_waveform(vc, sample_rate, samples, n_samples);

    int allow = 0;
    vc_event_t ev;
    while (vc_detector_step_event(vc, vad_prob, &ev) > 0) {
        if (ev.type == VC_EVENT_CUE_SUPPRESSED) {
            printf("[%.2fs] suppressed barge-in (%s=%.2f)\n",
                   ev.timestamp_sec, vc_class_name(ev.gate.suppressing_class),
                   ev.gate.suppressing_prob);
        }
        if (ev.gate.allow_barge_in) allow = 1;
    }
    return allow;
}

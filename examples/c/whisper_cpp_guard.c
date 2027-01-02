/* Guard whisper.cpp whisper_full() against cough/laughter/music hallucinations in 1 pass. */
#include "vocal_cues_api.h"
#include "whisper.h"
#include <stdio.h>
#include <stdlib.h>

int transcribe_guarded(struct whisper_context *wctx, const vc_model_t *vc,
                       const float *pcm16k, size_t n_samples) {
    float *clean = (float *)malloc(n_samples * sizeof(float));
    vc_asr_decision_t dec;
    size_t out_n = vc_filter_pcm_for_asr(vc, NULL, NULL, 16000, pcm16k, n_samples, clean, &dec);
    if (!dec.keep) {
        fprintf(stderr, "dropped non-speech (%s=%.2f)\n",
                vc_class_name(dec.dominant_cue), dec.dominant_cue_prob);
        free(clean);
        return 0;
    }
    struct whisper_full_params wp = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    int rc = whisper_full(wctx, wp, clean, (int)out_n);
    free(clean);
    return rc;
}

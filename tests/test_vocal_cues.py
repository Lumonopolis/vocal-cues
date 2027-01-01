"""Unit & parity test suite for vocal-cues (CPU-only, fast)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from vocal_cues.decode import BargeInGate, decode_events
from vocal_cues.export_onnx import export_all_variants
from vocal_cues.features import CHUNK_SAMPLES, SAMPLE_RATE, StreamingMelExtractor, extract_log_mel_np, extract_log_mel_torch
from vocal_cues.model import VocalCuesConfig, VocalCuesNet, count_parameters
from vocal_cues.runtime import SileroCompanionGate, StreamingVocalCuesSession, VocalCuesDetector
from vocal_cues.slicer import segment_active_envelope
from vocal_cues.taxonomy import CLASSES, FSD50K_ALLOWED_LICENSES, VOCALSOUND_TO_CLASS


def test_taxonomy_and_strict_license_whitelist() -> None:
    assert len(CLASSES) == 10
    assert CLASSES[:7] == (
        "laughter", "sigh", "cough", "throat_clearing", "sneeze", "sniff", "breathing"
    )
    assert CLASSES[7:] == ("music_singing", "crying_sobbing", "non_speech_alert")
    assert VOCALSOUND_TO_CLASS["throat clearing"] == "throat_clearing"
    assert VOCALSOUND_TO_CLASS["throatclearing"] == "throat_clearing"
    for lic in FSD50K_ALLOWED_LICENSES:
        assert "nc" not in lic.lower(), f"Non-commercial license leaked: {lic}"
        assert "sampling" not in lic.lower(), f"Sampling+ license leaked: {lic}"


def test_no_unlicensed_mit_ir_urls_or_downloads() -> None:
    """Guard against unlicensed MIT IR Survey URLs/archives re-entering vocal-cues code or docs."""
    forbidden = ("mcdermottlab.mit.edu", "irmaudio/audio.zip", "mit_ir.zip", "mit-ir-survey")
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in {".py", ".md", ".ts", ".js", ".json", ".toml", ".yml", ".yaml"}:
            continue
        if any(part in p.parts for part in ("data_cache", "artifacts", ".pytest_cache", "node_modules", "dist", "__pycache__")):
            continue
        if p.resolve() == Path(__file__).resolve():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore").lower()
        for bad in forbidden:
            assert bad not in txt, f"Forbidden unlicensed RIR reference {bad!r} found in {p.relative_to(ROOT)}"


def test_log_mel_np_torch_streaming_parity() -> None:
    rng = np.random.default_rng(42)
    wav = (rng.standard_normal(SAMPLE_RATE * 2) * 0.1).astype(np.float32)
    m_np = extract_log_mel_np(wav, norm="fixed")
    m_pt = extract_log_mel_torch(torch.from_numpy(wav), norm="fixed").numpy()
    assert m_np.shape == m_pt.shape == (200, 80)
    assert float(np.max(np.abs(m_np - m_pt))) < 1e-5

    ex = StreamingMelExtractor(norm="fixed")
    chunks = [ex.push(wav[i : i + CHUNK_SAMPLES]) for i in range(0, wav.size, CHUNK_SAMPLES)]
    m_st = np.concatenate([c for c in chunks if c.shape[0] > 0], axis=0)
    assert m_st.shape == m_np.shape
    assert float(np.max(np.abs(m_st - m_np))) < 1e-6


def test_model_offline_vs_20ms_streaming_and_onnx_sizes() -> None:
    torch.manual_seed(123)
    model = VocalCuesNet(VocalCuesConfig()).eval()
    n_params = count_parameters(model)
    assert 1_200_000 < n_params < 2_500_000

    rng = np.random.default_rng(7)
    wav = (rng.standard_normal(SAMPLE_RATE * 2) * 0.15).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        exported = export_all_variants(model, Path(td))
        assert exported["streaming_fp16"].stat().st_size < 4_500_000
        assert exported["streaming_int8"].stat().st_size <= int(2.50 * 1024 * 1024)  # strictly <= 2.50 MiB INT8!

        import onnxruntime as ort
        s_check = ort.InferenceSession(str(exported["streaming_int8"]), providers=["CPUExecutionProvider"])
        in_shapes = {i.name: i.shape for i in s_check.get_inputs()}
        assert in_shapes["h_in"][0] == 2 and in_shapes["h_in"][2] == 224
        assert in_shapes["conv_cache_in"][1:] == [208, 124]
        assert [o.name for o in s_check.get_outputs()] == ["cue_logits", "aux_logits", "h_out", "conv_cache_out"]

        det = VocalCuesDetector(exported["offline_fp32"])
        off_p, _ = det.predict_probs(wav)

        sess = StreamingVocalCuesSession(exported["streaming_fp32"], lookahead_frames=2, idle_reset_frames=0)
        preds = []
        for i in range(0, wav.size, CHUNK_SAMPLES):
            preds.extend(sess.push_pcm(wav[i : i + CHUNK_SAMPLES]))
        preds.extend(sess.flush())
        st_p = np.stack([p.raw_probs for p in preds[2:]], axis=0)

        assert st_p.shape == off_p.shape
        assert float(np.max(np.abs(st_p - off_p))) < 1e-4


def test_slicer_ignores_edge_click_and_locks_burst() -> None:
    rng = np.random.default_rng(99)
    wav = (rng.standard_normal(SAMPLE_RATE * 3) * 0.002).astype(np.float32)
    # Tiny mic button click at 0.00-0.02s
    wav[:240] += (rng.standard_normal(240) * 0.03).astype(np.float32)
    # Real vocal burst at 1.20-1.90s
    t = np.linspace(0, 0.7, int(0.7 * SAMPLE_RATE), dtype=np.float32)
    wav[int(1.2 * SAMPLE_RATE) : int(1.9 * SAMPLE_RATE)] += 0.25 * np.sin(2 * np.pi * 240 * t)
    spans = segment_active_envelope(wav, sr=SAMPLE_RATE)
    assert len(spans) == 1
    assert 1.10 <= spans[0].start_s <= 1.26
    assert 1.84 <= spans[0].end_s <= 2.00


def test_decode_events_and_barge_in_gate() -> None:
    probs = np.zeros((100, len(CLASSES)), dtype=np.float32)
    probs[20:40, 2] = 0.85  # cough 0.40s - 0.80s
    evs = decode_events(probs)
    assert len(evs) == 1
    assert evs[0].label == "cough"
    assert abs(evs[0].start_s - 0.40) < 0.03
    assert abs(evs[0].end_s - 0.80) < 0.03

    gate = BargeInGate()
    assert gate.cue_suppress_threshold == 0.08
    assert gate.allow_barge_in(0.85, np.zeros(len(CLASSES), dtype=np.float32)) is True
    assert gate.allow_barge_in(0.85, probs[25]) is False
    assert gate.allow_barge_in(0.20, np.zeros(len(CLASSES), dtype=np.float32)) is False

    # Single source of truth: Python defaults == demo_bundle/config.json == TypeScript constants
    import json
    from vocal_cues.taxonomy import (
        DEFAULT_CLASS_HANGOVER_FRAMES,
        DEFAULT_GATE_CLASS_THRESHOLDS,
        DEFAULT_SPEECH_CONFIRM_THRESHOLD,
        DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
        DEFAULT_THRESHOLDS,
    )

    cfg = json.loads((ROOT / "demo_bundle" / "config.json").read_text())
    assert cfg["barge_in_gate"]["cue_suppress_threshold"] == gate.cue_suppress_threshold
    assert cfg["barge_in_gate"]["speech_confirm_threshold"] == DEFAULT_SPEECH_CONFIRM_THRESHOLD
    assert cfg["barge_in_gate"]["speech_override_threshold"] == DEFAULT_SPEECH_OVERRIDE_THRESHOLD
    assert cfg["barge_in_gate"]["class_thresholds"] == DEFAULT_GATE_CLASS_THRESHOLDS
    assert cfg["barge_in_gate"]["class_hangover_frames"] == {
        k: v for k, v in DEFAULT_CLASS_HANGOVER_FRAMES.items() if k != "laughter"
    }
    for cls_name, expected_th in DEFAULT_GATE_CLASS_THRESHOLDS.items():
        assert gate.class_thresholds[CLASSES.index(cls_name)] == expected_th
    for cls_name, expected_h in DEFAULT_CLASS_HANGOVER_FRAMES.items():
        assert gate.class_hangover[CLASSES.index(cls_name)] == expected_h
    assert cfg["event_decoder"]["thresholds"] == DEFAULT_THRESHOLDS
    ts_src = (ROOT / "packages" / "vocal-cues-web" / "src" / "decode.ts").read_text()
    assert f"DEFAULT_GATE_THRESHOLD = {gate.cue_suppress_threshold:g}" in ts_src
    assert f"DEFAULT_SPEECH_CONFIRM_THRESHOLD = {DEFAULT_SPEECH_CONFIRM_THRESHOLD:g}" in ts_src
    assert f"DEFAULT_SPEECH_OVERRIDE_THRESHOLD = {DEFAULT_SPEECH_OVERRIDE_THRESHOLD:g}" in ts_src
    for cls_name, val in DEFAULT_THRESHOLDS.items():
        assert f"{cls_name}: {val:g}," in ts_src, f"TS DEFAULT_THRESHOLDS mismatch for {cls_name}: {val}"
    for cls_name, val in DEFAULT_GATE_CLASS_THRESHOLDS.items():
        assert f"{cls_name}: {val:g}," in ts_src, f"TS DEFAULT_GATE_CLASS_THRESHOLDS mismatch for {cls_name}: {val}"

    # Regeneration guard: build_demo_bundle.py must not copy legacy v2 artifacts and must write full schema
    builder_src = (ROOT / "eval" / "build_demo_bundle.py").read_text()
    assert '"v2"' not in builder_src and "eval_results_iter2" not in builder_src
    assert "streaming_fp32_probs_50hz" in builder_src and "mel_100hz_80" in builder_src
    assert "mit_ir_survey_excluded" in builder_src

    # Exclusive WTA decoding prevents simultaneous cross-class double-firing
    double_p = np.zeros((40, len(CLASSES)), dtype=np.float32)
    double_p[10:25, 2] = 0.92  # cough (dominant)
    double_p[10:25, 3] = 0.78  # throat_clearing (secondary)
    evs_wta = decode_events(double_p, exclusive=True)
    assert len(evs_wta) == 1 and evs_wta[0].label == "cough"

    # Per-class BargeInGate thresholds + speech_confirm + speech_override on music/alerts + dominant laughter
    pc_gate = BargeInGate(
        cue_suppress_threshold=0.06,
        class_thresholds={"cough": 0.04, "sigh": 0.22, "music_singing": 0.12, "non_speech_alert": 0.10},
        speech_confirm_threshold=0.58,
        speech_override_threshold=0.80,
    )
    p_breathy_speech = np.zeros(len(CLASSES), dtype=np.float32)
    p_breathy_speech[1] = 0.16
    p_cough_onset = np.zeros(len(CLASSES), dtype=np.float32)
    p_cough_onset[2] = 0.05
    p_music = np.zeros(len(CLASSES), dtype=np.float32)
    p_music[7] = 0.85
    p_bark = np.zeros(len(CLASSES), dtype=np.float32)
    p_bark[9] = 0.80
    p_laugh = np.zeros(len(CLASSES), dtype=np.float32)
    p_laugh[0] = 0.82
    assert pc_gate.allow_barge_in(0.90, p_breathy_speech, speech_prob=0.85) is True
    assert pc_gate.allow_barge_in(0.90, p_cough_onset, speech_prob=0.85) is False
    # Unconfirmed low-speech non-vocal noise is blocked unless dominant laughter is allowed!
    assert pc_gate.allow_barge_in(0.90, np.zeros(len(CLASSES), dtype=np.float32), speech_prob=0.10) is False
    assert pc_gate.allow_barge_in(0.90, p_laugh, speech_prob=0.10) is True
    # Pure background music / dog bark suppressed when speech_prob is low, ALLOWED when human speaks over it!
    assert pc_gate.allow_barge_in(0.90, p_music, speech_prob=0.10) is False
    assert pc_gate.allow_barge_in(0.90, p_music, speech_prob=0.85) is True
    assert pc_gate.allow_barge_in(0.90, p_bark, speech_prob=0.10) is False
    assert pc_gate.allow_barge_in(0.90, p_bark, speech_prob=0.85) is True
    # Single-mouth cough stays suppressed even if speech_prob is high
    assert pc_gate.allow_barge_in(0.90, p_cough_onset, speech_prob=0.95) is False


def test_iter3_8way_softmax_1batch_cpu_overfit_and_clean_fsd_filter() -> None:
    """Verify Iter-3 8-way Softmax CE converges cleanly on 1 CPU batch & keeps drop-in 7-class ONNX parity."""
    sys.path.insert(0, str(ROOT / "train"))
    from dataset import is_clean_single_source_fsd
    from train_and_eval_colab import compute_batch_loss
    from vocal_cues.features import extract_log_mel_torch

    assert is_clean_single_source_fsd({"classes": [6], "raw_labels": ["Breathing"]}) is True
    assert is_clean_single_source_fsd({"classes": [6], "raw_labels": ["Breathing", "Speech"]}) is False
    assert is_clean_single_source_fsd({"classes": [0, 2], "raw_labels": ["Laughter", "Cough"]}) is False

    torch.manual_seed(0)
    # Compact temporal lengths (1.0 s = 50 frames @ 50 Hz) for a fast <5s CPU overfit check
    B, T_50 = 4, 50
    t = torch.linspace(0.0, 1.0, SAMPLE_RATE)
    wavs = torch.stack([
        0.18 * torch.sin(2 * np.pi * 280 * t),   # class 0 (laughter)
        0.18 * torch.sin(2 * np.pi * 620 * t),   # class 2 (cough)
        0.18 * torch.sin(2 * np.pi * 1250 * t),  # class 6 (breathing)
        0.005 * torch.randn(SAMPLE_RATE),        # pure bg
    ])
    mel = extract_log_mel_torch(wavs, norm="fixed")
    y_cls = torch.zeros((B, T_50), dtype=torch.long)
    y_cls[0, 10:35] = 1
    y_cls[1, 10:35] = 3
    y_cls[2, 10:35] = 7
    w_cls = torch.ones((B, T_50), dtype=torch.float32)
    w_cls[:, 10:35] = 3.0

    y_clip = torch.zeros((B, len(CLASSES)), dtype=torch.float32)
    y_clip[0, 0] = 1.0
    y_clip[1, 2] = 1.0
    y_clip[2, 6] = 1.0
    batch = {
        "mode": torch.tensor([0, 0, 1, 1], dtype=torch.long),
        "has_span_frames": torch.tensor([1, 1, 1, 1], dtype=torch.long),
        "y_cls": y_cls,
        "w_cls": w_cls,
        "y_frame": torch.zeros((B, T_50, len(CLASSES))),
        "w_frame": torch.ones((B, T_50, len(CLASSES))),
        "y_aux": torch.zeros((B, T_50, 2)),
        "w_aux": torch.ones((B, T_50, 2)),
        "y_clip": y_clip,
        "m_clip": torch.ones((B, len(CLASSES))),
        "y_aux_clip": torch.zeros((B, 2)),
        "m_aux_clip": torch.ones((B, 2)),
        "vs_target": torch.tensor([-1, -1, -1, -1], dtype=torch.long),
        "valid_frames": torch.full((B,), T_50, dtype=torch.long),
    }

    cfg = VocalCuesConfig(use_bg_softmax=True, use_speech_bg_softmax=False, dropout=0.0, drop_path=0.0, head_dropout=0.0)
    model = VocalCuesNet(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3)

    init_loss = None
    final_loss = None
    for step in range(28):
        opt.zero_grad()
        lr_raw, lc, la = model.forward_train(mel)
        loss, _ = compute_batch_loss(lr_raw, lc, la, batch)
        if init_loss is None:
            init_loss = float(loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        final_loss = float(loss.detach())

    assert init_loss is not None and final_loss is not None
    assert final_loss < init_loss * 0.20, f"1-batch overfit failed: {init_loss:.4f} -> {final_loss:.4f}"

    model.eval()
    with torch.no_grad():
        lc, _ = model(mel)
        probs = torch.sigmoid(lc)
        # Mutual exclusivity check: sum of 7 foreground probabilities must never exceed 1.0
        assert float(probs.sum(dim=-1).max()) <= 1.0 + 1e-4
        assert float(probs[0, 15:30, 0].mean()) > 0.70
        assert float(probs[1, 15:30, 2].mean()) > 0.70
        assert float(probs[3, :, :].max()) < 0.25


def test_v02_12way_distillation_and_speech_present_overfit() -> None:
    """Verify v0.2 12-way [bg, speech, 10 cues] + 13-ch distillation + multi-label speech_present overfit."""
    sys.path.insert(0, str(ROOT / "train"))
    from cache_teacher_v02 import _ced_probs_from_logits, map_audioset527_to_13ch
    from train_v02 import compute_batch_loss, topk_pool_masked
    from vocal_cues.features import extract_log_mel_torch

    # 1. Verify AudioSet-527 -> 13ch mapping & CED double-sigmoid guard
    p527 = np.zeros((2, 527), dtype=np.float32)
    p527[0, 47] = 0.92   # Cough
    p527[0, 0] = 0.88    # Speech -> ch 11 (speech_present)
    p527[1, 153] = 0.86  # Piano -> ch 7 (music_singing)
    p527[1, 22] = 0.79   # Crying -> ch 8 (crying_sobbing)
    p527[1, 75] = 0.91   # Bark -> ch 9 (non_speech_alert)
    p527[1, 15] = 0.81   # Whispering -> ch 12
    p13 = map_audioset527_to_13ch(p527)
    assert p13.shape == (2, 13)
    assert abs(p13[0, 2] - 0.92) < 1e-6 and abs(p13[0, 11] - 0.88) < 1e-6
    assert abs(p13[1, 7] - 0.86) < 1e-6 and abs(p13[1, 8] - 0.79) < 1e-6 and abs(p13[1, 9] - 0.91) < 1e-6
    raw_prob = torch.tensor([[0.05, 0.95]])
    assert float((_ced_probs_from_logits(raw_prob, "mean") - raw_prob).abs().max()) == 0.0

    # 2. 1-batch CPU overfit proving music_singing + speech_present co-occur cleanly!
    torch.manual_seed(7)
    B, T_50 = 4, 50
    t = torch.linspace(0.0, 1.0, SAMPLE_RATE)
    wavs = torch.stack([
        0.18 * torch.sin(2 * np.pi * 220 * t),   # pure clean speech (class 1, speech_present=1)
        0.18 * torch.sin(2 * np.pi * 640 * t),   # speech over music (music_singing + speech_present=1!)
        0.18 * torch.sin(2 * np.pi * 1150 * t),  # pure singing/music (music_singing=1, speech_present=0)
        0.005 * torch.randn(SAMPLE_RATE),        # silence bg (class 0, speech_present=0)
    ])
    mel = extract_log_mel_torch(wavs, norm="fixed")
    y_cls = torch.zeros((B, T_50), dtype=torch.long)
    y_cls[0, :] = 1        # clean speech
    y_cls[1, :] = -100     # speech-over-music overlap: multi-label speech_present!
    y_cls[2, :] = 9        # pure music_singing (class_idx 7 + 2 = 9 in 12-way!)
    w_cls = torch.ones((B, T_50), dtype=torch.float32)

    y_aux = torch.zeros((B, T_50, 2), dtype=torch.float32)
    y_aux[0, :, 1] = 1.0   # speech_present = 1
    y_aux[1, :, 1] = 1.0   # speech_present = 1 over music!
    w_aux = torch.ones((B, T_50, 2), dtype=torch.float32) * 3.0

    t_clip = torch.zeros((B, 13), dtype=torch.float32)
    t_clip[1, 7] = 0.92; t_clip[1, 11] = 0.95  # CO-OCCURRING music_singing + speech_present!
    t_clip[2, 7] = 0.95; t_clip[2, 11] = 0.02  # pure music/singing, zero speech!

    t_frame = t_clip[:, None, :].expand(B, T_50, 13).clone()
    t_embed = torch.nn.functional.normalize(torch.randn(B, 768), dim=-1)

    y_clip = torch.zeros((B, len(CLASSES)), dtype=torch.float32)
    y_clip[1, 7] = 1.0
    y_clip[2, 7] = 1.0
    batch = {
        "mode": torch.tensor([0, 1, 0, 0], dtype=torch.long),
        "has_span_frames": torch.tensor([1, 0, 1, 1], dtype=torch.long),
        "is_hard_label": torch.tensor([1, 1, 1, 1], dtype=torch.long),
        "y_cls": y_cls,
        "w_cls": w_cls,
        "y_frame": torch.zeros((B, T_50, len(CLASSES))),
        "w_frame": torch.ones((B, T_50, len(CLASSES))),
        "y_aux": y_aux,
        "w_aux": w_aux,
        "y_env": torch.zeros((B, T_50, 3)),
        "y_clip": y_clip,
        "m_clip": torch.ones((B, len(CLASSES))),
        "y_aux_clip": torch.tensor([[0, 1], [0, 1], [0, 0], [0, 0]], dtype=torch.float32),
        "m_aux_clip": torch.ones((B, 2)),
        "vs_target": torch.tensor([-1, -1, -1, -1], dtype=torch.long),
        "valid_frames": torch.full((B,), T_50, dtype=torch.long),
        "t_clip_probs": t_clip,
        "has_teacher_clip": torch.tensor([0, 1, 0, 0], dtype=torch.long),
        "t_frame_probs": t_frame,
        "has_teacher_frame": torch.tensor([0, 1, 0, 0], dtype=torch.long),
        "t_embed": t_embed,
        "has_teacher_embed": torch.tensor([0, 1, 0, 0], dtype=torch.long),
    }

    cfg = VocalCuesConfig(dropout=0.0, drop_path=0.0, head_dropout=0.0)
    model = VocalCuesNet(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3)
    l0 = l1 = None
    for _ in range(28):
        opt.zero_grad()
        lr_raw, lc, la, le, fn = model.forward_train(mel, return_extras=True)
        loss, _ = compute_batch_loss(lr_raw, lc, la, batch, env_logits=le, feat_norm=fn, distill_proj=model.distill_proj)
        if l0 is None:
            l0 = float(loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        l1 = float(loss.detach())
    assert l0 is not None and l1 is not None and l1 < l0 * 0.25, f"v0.2 overfit failed: {l0:.3f} -> {l1:.3f}"

    model.eval()
    with torch.no_grad():
        lc, la = model(mel)
        p_cues = torch.sigmoid(lc)
        p_sp = torch.sigmoid(la[:, :, 1])
        assert float(p_cues.sum(dim=-1).max()) <= 1.0 + 1e-4
        assert float(p_cues[0].max()) < 0.15 and float(p_sp[0].mean()) > 0.75
        c1_mus = float(torch.sigmoid(topk_pool_masked(lc[1:2], torch.tensor([T_50]), k_max=12))[0, 7])
        c1_sp = float(torch.sigmoid(topk_pool_masked(la[1:2, :, 1:2], torch.tensor([T_50]), k_max=12))[0, 0])
        assert c1_mus > 0.70 and c1_sp > 0.70, f"Speech-over-music co-occurrence failed: mus={c1_mus:.3f}, sp={c1_sp:.3f}"
        assert float(p_cues[2, :, 7].mean()) > 0.70 and float(p_sp[2].mean()) < 0.25


def test_device_amp_mps_readiness_and_mmap_spawn_pickle() -> None:
    """Verify CPU-only device resolution (CUDA/MPS/CPU), MPS GradScaler safety, and spawn-safe mmap pickling."""
    import json
    import pickle
    from unittest import mock

    sys.path.insert(0, str(ROOT / "train"))
    from cache_teacher_targets_colab import resolve_device as cache_resolve_device
    from dataset import TeacherTargetStore
    from train_and_eval_colab import amp_settings, resolve_device

    # 1. Mocked device priority: cuda > mps > cpu (zero GPU/MPS initialization!)
    with mock.patch("torch.cuda.is_available", return_value=True):
        assert resolve_device("auto").type == "cuda"
        assert cache_resolve_device("auto").type == "cuda"
    with mock.patch("torch.cuda.is_available", return_value=False), mock.patch(
        "torch.backends.mps.is_available", return_value=True
    ):
        assert resolve_device("auto").type == "mps"
        assert cache_resolve_device("auto").type == "mps"
    with mock.patch("torch.cuda.is_available", return_value=False), mock.patch(
        "torch.backends.mps.is_available", return_value=False
    ):
        assert resolve_device("auto").type == "cpu"
        assert cache_resolve_device("auto").type == "cpu"
    assert resolve_device("cpu").type == "cpu"

    # 2. AMP settings: MPS NEVER enables GradScaler; CUDA preserves T4 fp16+scaler and SM80+ bf16
    assert amp_settings(torch.device("cpu")) == (False, "cpu", torch.float32, False)
    assert amp_settings(torch.device("mps"), mps_amp="off") == (False, "cpu", torch.float32, False)
    assert amp_settings(torch.device("mps"), mps_amp="bf16") == (True, "mps", torch.bfloat16, False)
    assert amp_settings(torch.device("mps"), mps_amp="fp16") == (True, "mps", torch.float16, False)
    with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
        "torch.cuda.get_device_capability", return_value=(7, 5)
    ):
        assert amp_settings(torch.device("cuda")) == (True, "cuda", torch.float16, True)
    with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
        "torch.cuda.get_device_capability", return_value=(8, 9)
    ):
        assert amp_settings(torch.device("cuda")) == (True, "cuda", torch.bfloat16, False)

    # 3. TeacherTargetStore pickle round-trip stays lightweight and re-mmaps zero-copy for macOS spawn workers
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        np.save(p / "clip_probs.npy", np.full((2, 12), 0.25, dtype=np.float16))
        np.save(p / "clip_embeds.npy", np.full((2, 768), 0.5, dtype=np.float16))
        np.save(p / "win_offsets.npy", np.array([0, 3, 5], dtype=np.int64))
        np.save(p / "win_probs.npy", np.full((5, 12), 0.75, dtype=np.float16))
        (p / "clip_ids.json").write_text(json.dumps(["a", "b"]))
        (p / "win_ids.json").write_text(json.dumps(["a", "b"]))
        store = TeacherTargetStore(p)
        blob = pickle.dumps(store)
        assert len(blob) < 512, f"Pickle bloated ({len(blob)} B): must only serialize cache_dir Path!"
        restored = pickle.loads(blob)
        assert isinstance(restored.clip_probs, np.memmap)
        assert isinstance(restored.clip_embeds, np.memmap)
        assert isinstance(restored.win_probs, np.memmap)
        assert restored.get_clip("a")[0].shape == (12,)
        assert restored.get_windows("a").shape == (3, 12)
        assert restored.get_clip("missing") == (None, None)


def test_cli_resolve_default_model_hf_hub_fallback_and_offline(tmp_path: Path, monkeypatch) -> None:
    """Verify CLI auto-downloads from Lumonopolis/vocal-cues when absent locally and honors HF_HUB_OFFLINE=1."""
    import sys
    import types
    from vocal_cues import cli

    fake_cached = tmp_path / "vocal_cues_streaming_int8.onnx"
    fake_cached.write_bytes(b"onnx")
    calls: list[dict[str, object]] = []

    def _fake_download(repo_id: str, filename: str, local_files_only: bool = False) -> str:
        calls.append({"repo_id": repo_id, "filename": filename, "local_files_only": local_files_only})
        if local_files_only:
            raise FileNotFoundError("not in offline cache")
        return str(fake_cached)

    fake_hf = types.SimpleNamespace(hf_hub_download=_fake_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.chdir(tmp_path)
    # Use a filename absent from local demo_bundle so fallback triggers deterministically
    fname = "vocal_cues_hub_fallback_test.onnx"

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    got = cli._resolve_default_model(None, fname)
    assert got == fake_cached
    assert calls[-1] == {"repo_id": "Lumonopolis/vocal-cues", "filename": fname, "local_files_only": False}

    # With HF_HUB_OFFLINE=1, passes local_files_only=True and returns None cleanly on cache miss
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    got_off = cli._resolve_default_model(None, fname)
    assert got_off is None
    assert calls[-1] == {"repo_id": "Lumonopolis/vocal-cues", "filename": fname, "local_files_only": True}

    # Explicit path always wins without hitting Hub
    n_before = len(calls)
    assert cli._resolve_default_model(fake_cached, fname) == fake_cached
    assert len(calls) == n_before

    # allow_hub=False (used for optional silero_vad.onnx) never hits Hub
    assert cli._resolve_default_model(None, fname, allow_hub=False) is None
    assert len(calls) == n_before


def test_post_cue_idle_state_reset_clears_stale_gru_cache() -> None:
    """Verify one-shot post-cue idle reset clears stale GRU/conv state after 0.5 s of quiet."""
    int8_path = ROOT / "demo_bundle" / "models" / "vocal_cues_streaming_int8.onnx"
    if not int8_path.is_file():
        pytest.skip("INT8 model not present")
    import soundfile as sf

    wav, sr = sf.read(ROOT / "demo_bundle" / "fixtures" / "parity_clip_1s.wav", dtype="float32")
    assert sr == SAMPLE_RATE
    sess = StreamingVocalCuesSession(int8_path, idle_reset_frames=25)
    for o in range(0, wav.size, CHUNK_SAMPLES):
        sess.push_pcm(wav[o : o + CHUNK_SAMPLES])
    assert sess._cue_seen is True
    assert float(np.linalg.norm(sess._h)) > 1.0

    # Feed 0.8 s of quiet silence -> one-shot reset should zero _h and _cc and disarm _cue_seen
    quiet = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
    reset_hit = False
    for _ in range(40):
        sess.push_pcm(quiet)
        if not sess._cue_seen and float(np.linalg.norm(sess._h)) == 0.0:
            reset_hit = True
            break
    assert reset_hit, "Expected one-shot post-cue idle reset to clear GRU state during silence"
    assert float(np.linalg.norm(sess._cc)) == 0.0


def test_cli_bench_and_detect_default_model_without_flag(tmp_path: Path, monkeypatch, capsys) -> None:
    """Verify `vocal-cues bench --seconds ...` and `vocal-cues detect <wav>` work without --model."""
    import json
    import soundfile as sf
    from vocal_cues import cli

    fake_stream = tmp_path / "vocal_cues_streaming_int8.onnx"
    fake_stream.write_bytes(b"0" * 4096)
    fake_offline = tmp_path / "vocal_cues_offline_fp16.onnx"
    fake_offline.write_bytes(b"1" * 4096)
    resolved: list[tuple[Path | None, str]] = []

    def _fake_resolve(explicit: Path | None, filename: str, **kwargs) -> Path | None:
        resolved.append((explicit, filename))
        return fake_stream if "streaming" in filename else fake_offline

    class _FakeStreamSess:
        def __init__(self, model_path: Path, threads: int = 1) -> None:
            self.model_path = model_path
        def reset(self) -> None:
            pass
        def push_pcm(self, chunk: np.ndarray) -> list[object]:
            return []

    class _FakeDet:
        def __init__(self, model_path: Path, thresholds=None) -> None:
            self.model_path = model_path
        def detect(self, wav: np.ndarray) -> list[object]:
            return []

    monkeypatch.setattr(cli, "_resolve_default_model", _fake_resolve)
    monkeypatch.setattr(cli, "StreamingVocalCuesSession", _FakeStreamSess)
    monkeypatch.setattr(cli, "VocalCuesDetector", _FakeDet)

    cli.main(["bench", "--seconds", "0.2"])
    out_bench = json.loads(capsys.readouterr().out)
    assert out_bench["model"] == str(fake_stream)
    assert out_bench["chunks_20ms"] == 10
    assert resolved[-1] == (None, "vocal_cues_streaming_int8.onnx")

    wav_p = tmp_path / "sample.wav"
    sf.write(wav_p, np.zeros(SAMPLE_RATE // 2, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")
    cli.main(["detect", str(wav_p)])
    out_det = json.loads(capsys.readouterr().out)
    assert out_det["file"] == str(wav_p) and out_det["events"] == []
    assert resolved[-1] == (None, "vocal_cues_offline_fp16.onnx")

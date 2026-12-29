"""Causal ConvNeXt-TCN + 1-layer UniGRU streaming vocal-cues detector (<=4.5 MB INT8, drop-in ONNX)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from vocal_cues.taxonomy import N_AUX, N_CLASSES

N_ENV_AUX: int = 3  # Training-only auxiliary multi-label teacher head: [speech, whispering, music]


@dataclass(frozen=True)
class VocalCuesConfig:
    n_mels: int = 80
    channels: int = 256
    mlp_ratio: float = 2.5  # 256 -> 640 -> 256 (~3.90M params, 4.28 MiB / 4.49 MB INT8, exact h=[1,1,256] cc=[1,256,248])
    kernel_size: int = 5
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 1, 2, 4, 8, 16)
    gru_hidden: int = 256
    gru_layers: int = 1
    lookahead_frames: int = 2  # 40 ms bounded lookahead at 50 Hz
    n_classes: int = N_CLASSES
    n_aux: int = N_AUX
    dropout: float = 0.20
    drop_path: float = 0.14
    head_dropout: float = 0.25
    use_bg_softmax: bool = True  # Mutually-exclusive softmax head -> drop-in 7-class log-odds
    use_speech_bg_softmax: bool = True  # Iter-4: 9-way [bg_noise, speech, 7 cues] -> drop-in 7-class log-odds
    distill_embed_dim: int = 768  # Training-only teacher embedding projector (omitted from ONNX export)

    @property
    def conv_cache_frames(self) -> int:
        return sum((self.kernel_size - 1) * d for d in self.dilations)


class CausalConvNeXtBlock(nn.Module):
    """Causal dilated 1D ConvNeXt block with exact explicit streaming ring cache."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        mlp_ratio: float = 2.5,
        dropout: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.left_pad = (kernel_size - 1) * dilation
        self.drop_path = drop_path

        self.dwconv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=channels,
            padding=0,
        )
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        hidden = int(round(channels * mlp_ratio))
        self.pwconv1 = nn.Linear(channels, hidden)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(hidden, channels)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.gamma = nn.Parameter(torch.full((channels,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_pad = F.pad(x, (self.left_pad, 0))
        x = self.dwconv(x_pad)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv2(self.act(self.pwconv1(x)))
        x = self.drop(x * self.gamma).transpose(1, 2)
        if self.training and self.drop_path > 0.0:
            keep = 1.0 - self.drop_path
            mask = torch.empty((x.shape[0], 1, 1), dtype=x.dtype, device=x.device).bernoulli_(keep) / keep
            x = x * mask
        return residual + x

    def forward_stream(
        self, x: torch.Tensor, cache_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = x
        x_cat = torch.cat([cache_in, x], dim=-1)
        cache_out = x_cat[:, :, -self.left_pad :]
        x = self.dwconv(x_cat)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv2(self.act(self.pwconv1(x)))
        x = x * self.gamma
        return residual + x.transpose(1, 2), cache_out


class SpectralFreqStem(nn.Module):
    """Per-20ms chunk-stateless frequency-equivariant Conv1d stem (80 mels -> channels)."""

    def __init__(self, n_mels: int = 80, out_channels: int = 256) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(2, 32, kernel_size=5, stride=2, padding=2)
        self.gn1 = nn.GroupNorm(8, 32)
        self.res1 = nn.Conv1d(32, 32, kernel_size=5, padding=2)
        self.gn1r = nn.GroupNorm(8, 32)

        self.conv2 = nn.Conv1d(32, 48, kernel_size=3, stride=2, padding=1)
        self.gn2 = nn.GroupNorm(8, 48)
        self.res2 = nn.Conv1d(48, 48, kernel_size=3, padding=1)
        self.gn2r = nn.GroupNorm(8, 48)

        self.conv3 = nn.Conv1d(48, 64, kernel_size=3, stride=2, padding=1)
        self.gn3 = nn.GroupNorm(8, 64)

        f_out = (((n_mels + 1) // 2 + 1) // 2 + 1) // 2
        self.proj = nn.Linear(64 * f_out, out_channels)
        self.out_norm = nn.LayerNorm(out_channels, eps=1e-6)
        self.act = nn.GELU()

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Map mel [B, T_10ms, 80] -> [B, out_channels, T_50hz]."""
        b, t_in, f = mel.shape
        t50 = t_in // 2
        x = mel[:, : t50 * 2, :].reshape(b * t50, 2, f)
        x = self.act(self.gn1(self.conv1(x)))
        x = x + self.act(self.gn1r(self.res1(x)))
        x = self.act(self.gn2(self.conv2(x)))
        x = x + self.act(self.gn2r(self.res2(x)))
        x = self.act(self.gn3(self.conv3(x)))
        x = x.reshape(b, t50, -1)
        x = self.act(self.out_norm(self.proj(x)))
        return x.transpose(1, 2)


class VocalCuesNet(nn.Module):
    """Frequency-equivariant Causal ConvNeXt-TCN + UniGRU detector (100 Hz Mel -> 50 Hz logits)."""

    def __init__(self, config: VocalCuesConfig | None = None) -> None:
        super().__init__()
        self.config = config or VocalCuesConfig()
        c = self.config.channels

        self.stem = SpectralFreqStem(n_mels=self.config.n_mels, out_channels=c)

        n_blocks = max(1, len(self.config.dilations))
        self.blocks = nn.ModuleList(
            [
                CausalConvNeXtBlock(
                    channels=c,
                    kernel_size=self.config.kernel_size,
                    dilation=d,
                    mlp_ratio=self.config.mlp_ratio,
                    dropout=self.config.dropout,
                    drop_path=self.config.drop_path * (i / max(1, n_blocks - 1)),
                )
                for i, d in enumerate(self.config.dilations)
            ]
        )

        if self.config.gru_layers > 0:
            self.gru: nn.GRU | None = nn.GRU(
                input_size=c,
                hidden_size=self.config.gru_hidden,
                num_layers=self.config.gru_layers,
                batch_first=True,
                bidirectional=False,
            )
            out_dim = self.config.gru_hidden
        else:
            self.gru = None
            out_dim = c

        self.out_norm = nn.LayerNorm(out_dim, eps=1e-6)
        self.head_drop = nn.Dropout(self.config.head_dropout) if self.config.head_dropout > 0.0 else nn.Identity()
        if self.config.use_bg_softmax and self.config.use_speech_bg_softmax:
            head_out = self.config.n_classes + 2  # [bg_noise, speech, 7 cues]
        elif self.config.use_bg_softmax:
            head_out = self.config.n_classes + 1  # [bg, 7 cues]
        else:
            head_out = self.config.n_classes
        self.cue_head = nn.Linear(out_dim, head_out)
        self.aux_head = nn.Linear(out_dim, self.config.n_aux)

        # Training-only distillation heads (never traced in forward() / forward_stream() -> 0 B ONNX cost)
        self.env_head = nn.Linear(out_dim, N_ENV_AUX)
        self.distill_proj = (
            nn.Linear(out_dim, self.config.distill_embed_dim)
            if self.config.distill_embed_dim > 0
            else None
        )

    def init_state(
        self, batch_size: int = 1, device: torch.device | None = None, dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_layers = max(1, self.config.gru_layers)
        h_dim = self.config.gru_hidden if self.config.gru_layers > 0 else 1
        h_in = torch.zeros(h_layers, batch_size, h_dim, device=device, dtype=dtype)
        conv_cache_in = torch.zeros(
            batch_size, self.config.channels, self.config.conv_cache_frames, device=device, dtype=dtype
        )
        return h_in, conv_cache_in

    def _encode_stem(self, mel: torch.Tensor) -> torch.Tensor:
        return self.stem(mel)

    def _softmax_to_cue_logits(self, raw: torch.Tensor) -> torch.Tensor:
        """Convert 8-way or 9-way logits into drop-in 7-class log-odds where sigmoid(out) == softmax(raw)[fg:]."""
        fg_start = 2 if (self.config.use_bg_softmax and self.config.use_speech_bg_softmax) else 1
        probs_fg = F.softmax(raw, dim=-1)[..., fg_start:]
        p_clamped = probs_fg.clamp(min=1e-6, max=1.0 - 1e-6)
        return torch.log(p_clamped / (1.0 - p_clamped))

    def _decode_heads(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.out_norm(seq)
        raw = self.cue_head(feat)
        cue_logits = self._softmax_to_cue_logits(raw) if self.config.use_bg_softmax else raw
        return cue_logits, self.aux_head(feat)

    def forward_train(
        self, mel: torch.Tensor, return_extras: bool = False
    ) -> tuple[torch.Tensor, ...]:
        """Training pass returning (raw_logits, cue_logits_7, aux_logits_2[, env_logits_3, feat_norm])."""
        la = self.config.lookahead_frames
        mel_in = F.pad(mel, (0, 0, 0, la * 2)) if la > 0 else mel
        x = self._encode_stem(mel_in)
        for block in self.blocks:
            x = block(x)
        seq = x.transpose(1, 2)
        if self.gru is not None:
            seq, _ = self.gru(seq)
        if la > 0:
            seq = seq[:, la:, :]
        feat_norm = self.out_norm(seq)
        feat = self.head_drop(feat_norm)
        raw = self.cue_head(feat)
        cue_logits = self._softmax_to_cue_logits(raw) if self.config.use_bg_softmax else raw
        aux_logits = self.aux_head(feat)
        if return_extras:
            env_logits = self.env_head(feat)
            return raw, cue_logits, aux_logits, env_logits, feat_norm
        return raw, cue_logits, aux_logits

    def forward(self, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Offline pass with bounded lookahead (default 2 frames = 40 ms): mel [B, T_10ms, 80] -> 50 Hz."""
        la = self.config.lookahead_frames
        mel_in = F.pad(mel, (0, 0, 0, la * 2)) if la > 0 else mel
        x = self._encode_stem(mel_in)
        for block in self.blocks:
            x = block(x)
        seq = x.transpose(1, 2)
        if self.gru is not None:
            seq, _ = self.gru(seq)
        if la > 0:
            seq = seq[:, la:, :]
        return self._decode_heads(seq)

    def forward_stream(
        self,
        mel_chunk: torch.Tensor,
        h_in: torch.Tensor,
        conv_cache_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly causal streaming pass with explicit GRU + ConvNeXt caches (drop-in 7-class log-odds)."""
        x = self._encode_stem(mel_chunk)
        offset = 0
        next_caches: list[torch.Tensor] = []
        for block in self.blocks:
            pad = block.left_pad
            block_cache = conv_cache_in[:, :, offset : offset + pad]
            x, new_cache = block.forward_stream(x, block_cache)
            next_caches.append(new_cache)
            offset += pad
        conv_cache_out = torch.cat(next_caches, dim=-1)
        seq = x.transpose(1, 2)
        if self.gru is not None:
            seq, h_out = self.gru(seq, h_in)
        else:
            h_out = h_in
        cue_logits, aux_logits = self._decode_heads(seq)
        return cue_logits, aux_logits, h_out, conv_cache_out


class StreamingVocalCuesWrapper(nn.Module):
    """ONNX-exportable wrapper exposing forward_stream as forward()."""

    def __init__(self, model: VocalCuesNet) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        mel_chunk: torch.Tensor,
        h_in: torch.Tensor,
        conv_cache_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.model.forward_stream(mel_chunk, h_in, conv_cache_in)


def count_parameters(model: nn.Module, deploy_only: bool = True) -> int:
    total = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if deploy_only and (name.startswith("env_head.") or name.startswith("distill_proj.")):
            continue
        total += p.numel()
    return total

"""
2D U-Net for flow matching on the 64x64 (I1, I2) grid.

Input channels:
  - ch 0: interpolated state x_t (64x64, zero where masked)
  - ch 1: admissibility mask (fixed, 1 = valid, 0 = outside domain)
  - ch 2: observed W values at conditioning locations (sparse)
  - ch 3: observation mask (1 = observed, 0 = unobserved)

Output: predicted velocity v_theta (64x64, single channel)

The model learns to predict the velocity field v = x_1 - x_0 that transports
noise (x_0) to data (x_1) along straight paths.

NOTE: t is continuous in [0, 1]. The sinusoidal embedding expects inputs
in [0, 1000] range, so the forward pass scales t by 1000.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Building blocks
# ============================================================

class SinusoidalTimeEmbedding(nn.Module):
    """Map continuous time t -> embedding vector.
    
    Designed for integer inputs in [0, 999]. For flow matching where
    t in [0, 1], the caller MUST scale t by 1000 before passing.
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return emb


class ResBlock(nn.Module):
    """Residual block with time-conditioning via FiLM."""
    def __init__(self, in_ch, out_ch, time_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_ch * 2),
        )
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        # Without autograd (inference) the SiLU runs in place on the fresh
        # GroupNorm output: the same elementwise kernel, bit for bit, one
        # temporary less. With grad enabled (training) the call is unchanged.
        ip = not torch.is_grad_enabled()
        h = self.conv1(F.silu(self.norm1(x), inplace=ip))
        scale, shift = self.time_mlp(t_emb).chunk(2, dim=-1)
        h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h), inplace=ip)))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Self-attention at low resolution."""
    def __init__(self, ch, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(min(8, ch), ch)
        self.attn = nn.MultiheadAttention(ch, num_heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        h = h.reshape(B, C, H * W).permute(0, 2, 1)
        h, _ = self.attn(h, h, h)
        h = h.permute(0, 2, 1).reshape(B, C, H, W)
        return x + h


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)
    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)
    def forward(self, x):
        if torch.is_grad_enabled() or not x.is_contiguous():
            x = F.interpolate(x, scale_factor=2, mode='nearest')
        else:
            # Inference on an NCHW-contiguous input: the same nearest copy as
            # an expand + reshape (bitwise equal, ~4x cheaper on CPU). Training
            # keeps F.interpolate, whose backward sums in another order, and a
            # channels_last input keeps it so the memory format is preserved.
            B, C, H, W = x.shape
            x = x[:, :, :, None, :, None].expand(B, C, H, 2, W, 2).reshape(B, C, 2 * H, 2 * W)
        return self.conv(x)


# ============================================================
# U-Net
# ============================================================

class SimpleUNet2D(nn.Module):
    """
    U-Net for 64x64 grid flow matching.
    
    Resolution: 64 -> 32 -> 16 -> 8 -> 16 -> 32 -> 64
    Channels:   64 -> 128 -> 256 -> 512 -> 256 -> 128 -> 64
    Attention at 8x8 and 16x16.
    
    IMPORTANT: t must be in [0, 1]. It is scaled by 1000 internally
    to match the sinusoidal embedding frequency range.
    """
    def __init__(self, in_channels=4, out_channels=1, time_dim=256, dropout=0.1,
                 num_classes=None, null_class_idx=None, use_coord_conv=False):
        """
        Parameters
        ----------
        num_classes : int or None
            If set, enable the class-conditioning path (Stage 4 / Treatment 1).
            The model gains a ``self.class_embed = nn.Embedding(num_classes,
            time_dim)`` module that is zero-initialised so that for
            ``class_id = null_class_idx`` the forward pass is bit-identical to
            the unconditional (pre-Stage-4) behaviour. Leave ``None`` to run
            the Stage-3 / v2 / unconditional model untouched.
        null_class_idx : int or None
            Index reserved for the null / unconditional class. Required when
            ``num_classes`` is set; typically ``num_classes - 1`` (e.g. 13
            for the 13 Treloar-fitted families + 1 null at index 13).
        use_coord_conv : bool
            When True, concatenate 2D normalized grid coordinate channels
            (y, x) in [-1, 1] before the initial convolution so that spatial
            convolutions are coordinate-aware on graded stretch grids.
        """
        super().__init__()
        self.in_channels = int(in_channels)
        self.use_coord_conv = bool(use_coord_conv)

        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Optional class embedding (Stage 4 Treatment 1). Zero-init preserves
        # pre-Stage-4 behaviour on warm-start with ``class_id = null``.
        self.num_classes = num_classes
        self.null_class_idx = null_class_idx
        if num_classes is not None:
            if null_class_idx is None:
                raise ValueError(
                    "null_class_idx must be set when num_classes is set")
            if not (0 <= null_class_idx < num_classes):
                raise ValueError(
                    f"null_class_idx={null_class_idx} out of range "
                    f"[0, {num_classes})")
            self.class_embed = nn.Embedding(num_classes, time_dim)
            nn.init.zeros_(self.class_embed.weight)

        # Input
        conv_in_channels = self.in_channels + (2 if self.use_coord_conv else 0)
        self.input_conv = nn.Conv2d(conv_in_channels, 64, 3, padding=1)
        
        # Encoder: 64x64
        self.enc1a = ResBlock(64, 64, time_dim, dropout)
        self.enc1b = ResBlock(64, 64, time_dim, dropout)
        self.down1 = Downsample(64)
        
        # Encoder: 32x32
        self.enc2a = ResBlock(64, 128, time_dim, dropout)
        self.enc2b = ResBlock(128, 128, time_dim, dropout)
        self.down2 = Downsample(128)
        
        # Encoder: 16x16
        self.enc3a = ResBlock(128, 256, time_dim, dropout)
        self.enc3b = ResBlock(256, 256, time_dim, dropout)
        self.enc3_attn = AttentionBlock(256)
        self.down3 = Downsample(256)
        
        # Bottleneck: 8x8
        self.mid1 = ResBlock(256, 512, time_dim, dropout)
        self.mid_attn = AttentionBlock(512)
        self.mid2 = ResBlock(512, 512, time_dim, dropout)
        
        # Decoder: 8x8 -> 16x16
        self.up3 = Upsample(512)
        self.dec3a = ResBlock(512 + 256, 256, time_dim, dropout)
        self.dec3b = ResBlock(256, 256, time_dim, dropout)
        self.dec3_attn = AttentionBlock(256)
        
        # Decoder: 16x16 -> 32x32
        self.up2 = Upsample(256)
        self.dec2a = ResBlock(256 + 128, 128, time_dim, dropout)
        self.dec2b = ResBlock(128, 128, time_dim, dropout)
        
        # Decoder: 32x32 -> 64x64
        self.up1 = Upsample(128)
        self.dec1a = ResBlock(128 + 64, 64, time_dim, dropout)
        self.dec1b = ResBlock(64, 64, time_dim, dropout)
        
        # Output
        self.out_norm = nn.GroupNorm(8, 64)
        self.out_conv = nn.Conv2d(64, out_channels, 3, padding=1)
    
    def forward(self, x, t, class_id=None):
        """
        Args:
            x: (B, 4, 64, 64) — [x_t, domain_mask, obs_W, obs_mask]
            t: (B,) — continuous time in [0, 1]
            class_id: (B,) int64 or None. Only used when the model was
                constructed with ``num_classes``. When ``None``, the null
                token is used (unconditional). With zero-init, this is
                bit-identical to the pre-Stage-4 model.
        Returns:
            v_pred: (B, 1, 64, 64) — predicted velocity field
        """
        # CRITICAL: scale t from [0,1] to [0,1000] for sinusoidal embedding
        t_emb = self.time_embed(t * 1000.0)

        # Stage 4: class-conditioning (additive with time embedding). Only
        # active if the model was constructed with ``num_classes``. With
        # zero-init of ``class_embed``, any ``class_id`` (including the
        # null token) contributes zero until training moves the weights.
        if getattr(self, "class_embed", None) is not None:
            if class_id is None:
                class_id = torch.full(
                    (x.shape[0],), self.null_class_idx,
                    dtype=torch.long, device=x.device)
            t_emb = t_emb + self.class_embed(class_id)
        
        # Encoder
        if self.input_conv.in_channels == x.shape[1] + 2:
            B, _, H, W = x.shape
            yy = torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
            xx = torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
            x = torch.cat([x, yy, xx], dim=1)
        h = self.input_conv(x)
        h1 = self.enc1b(self.enc1a(h, t_emb), t_emb)
        
        h = self.down1(h1)
        h2 = self.enc2b(self.enc2a(h, t_emb), t_emb)
        
        h = self.down2(h2)
        h3 = self.enc3_attn(self.enc3b(self.enc3a(h, t_emb), t_emb))
        
        h = self.down3(h3)
        
        # Bottleneck
        h = self.mid1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid2(h, t_emb)
        
        # Decoder
        h = self.up3(h)
        h = torch.cat([h, h3], dim=1)
        h = self.dec3_attn(self.dec3b(self.dec3a(h, t_emb), t_emb))
        
        h = self.up2(h)
        h = torch.cat([h, h2], dim=1)
        h = self.dec2b(self.dec2a(h, t_emb), t_emb)
        
        h = self.up1(h)
        h = torch.cat([h, h1], dim=1)
        h = self.dec1b(self.dec1a(h, t_emb), t_emb)
        
        return self.out_conv(F.silu(self.out_norm(h)))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

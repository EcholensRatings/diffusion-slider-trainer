"""
Score-conditioned slider LoRA trainer for MOSS-Image (OpenMOSS).

Every image's score (its folder name) is mapped linearly onto the LoRA strength:

    strength = -1 + 2 * (score - score_min) / (SCORE_MAX - score_min)

so score 10 -> +1, the lowest score -> -1, and the midpoint -> 0 (LoRA off, i.e.
the base model). Each training step applies the LoRA at that image's strength
and uses the ordinary flow-matching loss on that image. A LoRA's weight delta is
linear in its strength, so the only way to fit both ends at once is to learn the
direction that separates high scores from low ones: a slider. The strength you
set in Forge Neo / ComfyUI is exactly the strength used here.

Output keys use ai-toolkit's MOSS layout
(diffusion_model.layers.N.proj.{q,k,v,o,ffn_up_gate,ffn_down}.lora_A/B.weight, no
alpha: the scale is baked into lora_B). Forge Neo and ComfyUI load that format on
both fused-qkv (ComfyUI-saved) and split-qkv (official) checkpoints.

Run from this folder:
    venv\\Scripts\\python.exe train_moss_slider.py

First run downloads the Qwen3.5-9B text encoder (~17 GB) and the FLUX.2 VAE from
HF_REPO into the Hugging Face cache. The text encoder only runs once, on the CPU,
to encode the few prompts below; the embeddings are cached in OUTPUT_DIR.
"""

import gc
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset, Sampler

# =============================================================================
# Config
# =============================================================================
DATA_DIR = Path(__file__).resolve().parent
# Folder under DATA_DIR -> caption for its images. Sub-folders are named by score.
GROUPS = {
    "men": "a photo of a man",
    "women": "a photo of a woman",
}
SCORE_MAX = 10.0                # this score -> strength +1
SCORE_MIN_PER_GROUP = True      # True: each group's lowest score -> -1. False: lowest score across all groups -> -1.

TRANSFORMER_PATH = DATA_DIR / "model" / "moss_image_sft_bf16.safetensors"  # MOSS-Image transformer checkpoint
HF_REPO = "OpenMOSS-Team/MOSS-Image-Base"  # text encoder, tokenizer and VAE come from here

OUTPUT_DIR = DATA_DIR / "output"
OUTPUT_NAME = "moss_attractiveness_slider"

# LoRA
RANK = 16
ALPHA = 16.0
LORA_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
SKIP_LORA_LAYERS = (22,)        # MOSS skips block 22 in the CFG negative branch; ai-toolkit's MOSS LoRAs leave it out too

# Data
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
MIN_SHORT_SIDE = 448            # smaller images are dropped so nothing gets heavily upscaled (blur would leak into the slider)
TRAIN_AREA = 512 * 512          # every image is resized to ~this many pixels, aspect kept, sides multiples of 16
MAX_ASPECT = 2.0                # center-crop anything more elongated than 2:1
BALANCE_POWER = 0.5             # per-image sampling weight = 1 / (images with that score) ** power; 0 = natural mix, 1 = every score equally often
CAPTION_DROPOUT = 0.1           # fraction of steps trained on the empty prompt, so the CFG negative branch moves with the slider
FLIP_PROB = 0.5
NUM_WORKERS = 4

# Optimization
MAX_STEPS = 2000                # optimizer steps
GRAD_ACCUM = 8                  # images per optimizer step (micro-batch is 1 image)
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 100
GRAD_CLIP = 1.0
TIMESTEP_SHIFT = 3.0            # sigma = shift(sigmoid(N(0,1))); MOSS samples with shift 5
SEED = 0

# Memory
BASE_FP8 = True                 # frozen block weights in fp8 with per-row scales (~4.7 GB instead of ~9.5 GB)
GRADIENT_CHECKPOINTING = True
TEXT_ENCODER_DEVICE = "cpu"     # Qwen3.5-9B is ~18 GB in bf16, more than the GPU has; it only encodes a handful of prompts

# Checkpoints and preview grids
SAVE_EVERY = 250
RESUME = True                   # continue from OUTPUT_DIR/train_state.pt if it exists
LOG_EVERY = 10
SAMPLE_EVERY = 250              # 0 disables previews
SAMPLE_PROMPTS = [
    "A candid photograph of a man in a denim jacket standing on a city street, natural daylight.",
    "A candid photograph of a woman in a red sweater sitting in a cafe, soft window light.",
]
SAMPLE_MULTIPLIERS = (-1.0, -0.5, 0.0, 0.5, 1.0)
SAMPLE_WIDTH = 768
SAMPLE_HEIGHT = 768
SAMPLE_STEPS = 30
SAMPLE_CFG = 3.0
SAMPLE_UNCOND_SKIP_LAYERS = (22,)  # MOSS default: negative branch skips block 22
SAMPLE_SHIFT = 5.0
SAMPLE_SEED = 42

DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16


# =============================================================================
# MOSS-Image transformer
# Port of OpenMOSS's reference pipeline_moss_image.py (Apache-2.0) with frozen
# (optionally fp8) base weights, LoRA on the block projections and gradient
# checkpointing. One text length per batch (training uses batch size 1).
# =============================================================================
class FrozenLinear(nn.Module):
    def __init__(self, weight, bias, fp8):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        weight = weight.to(DEVICE)
        if fp8:
            fp8_max = torch.finfo(torch.float8_e4m3fn).max
            scale = (weight.float().abs().amax(1, keepdim=True).clamp(min=1e-12) / fp8_max).to(DTYPE)
            q = (weight.float() / scale.float()).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
            self.register_buffer("weight", q)
            self.register_buffer("scale", scale)
        else:
            self.register_buffer("weight", weight.to(DTYPE))
            self.register_buffer("scale", None)
        self.register_buffer("bias", None if bias is None else bias.to(DEVICE, DTYPE))

    def forward(self, x):
        w = self.weight.to(x.dtype)
        if self.scale is not None:
            w = w * self.scale
        return F.linear(x, w, self.bias)


class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(RANK, base.in_features, device=DEVICE))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, RANK, device=DEVICE))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.multiplier = 0.0

    def forward(self, x):
        y = self.base(x)
        if self.multiplier == 0.0:
            return y
        lora = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return y + lora * (self.multiplier * ALPHA / RANK)


class RMSNorm(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.register_buffer("weight", weight.to(DEVICE, DTYPE))

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return y.to(x.dtype) * self.weight


def situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def rotate(x, rope):
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def attention(q, k, v, rope, heads):
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    q = rotate(q.reshape(shape), rope).transpose(1, 2)
    k = rotate(k.reshape(shape), rope).transpose(1, 2)
    v = v.reshape(shape).transpose(1, 2)
    return F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v).transpose(1, 2).flatten(2)


def rope_table(height, width, text_len, head_dim, device):
    # Axes (r, f, h, w); sequence order is image tokens then text tokens.
    num_bands = head_dim // 8
    bands = (1 / (10000.0 ** (torch.arange(num_bands, dtype=torch.float32) / num_bands))).to(device)
    h, w = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    image = torch.stack((torch.zeros_like(h), torch.full_like(h, text_len), h, w), -1).flatten(0, 1).float()
    image[:, 2] -= (height - 1) / 2
    image[:, 3] -= (width - 1) / 2
    text = torch.zeros(text_len, 4, device=device, dtype=torch.float32)
    text[:, 1] = torch.arange(text_len, device=device)
    phase = torch.cat((image, text), 0).unsqueeze(-1) * bands
    return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)


class TextBlock(nn.Module):
    def __init__(self, sd, p, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(sd.pop(p + "norm1.weight")), RMSNorm(sd.pop(p + "norm2.weight"))
        self.q_norm, self.k_norm = RMSNorm(sd.pop(p + "q_norm.weight")), RMSNorm(sd.pop(p + "k_norm.weight"))
        for name in ("qkv", "proj", "ffn_gate", "ffn_up", "ffn_down"):
            setattr(self, name, FrozenLinear(sd.pop(p + name + ".weight"), sd.pop(p + name + ".bias"), False))

    def forward(self, x, rope):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj(attention(q, k, v, rope, self.heads))
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class Block(nn.Module):
    def __init__(self, sd, p, heads, index):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(sd.pop(p + "norm1.weight")), RMSNorm(sd.pop(p + "norm2.weight"))
        self.q_norm, self.k_norm = RMSNorm(sd.pop(p + "q_norm.weight")), RMSNorm(sd.pop(p + "k_norm.weight"))
        if p + "proj.qkv.weight" in sd:  # ComfyUI-saved checkpoints fuse q/k/v
            q, k, v = sd.pop(p + "proj.qkv.weight").chunk(3, 0)
        else:
            q, k, v = (sd.pop(f"{p}proj.{n}.weight") for n in ("q", "k", "v"))
        weights = {"q": q, "k": k, "v": v, "o": sd.pop(p + "proj.o.weight"),
                   "ffn_up_gate": sd.pop(p + "proj.ffn_up_gate.weight"), "ffn_down": sd.pop(p + "proj.ffn_down.weight")}
        self.proj = nn.ModuleDict()
        for name, w in weights.items():
            layer = FrozenLinear(w, None, BASE_FP8)
            if name in LORA_TARGETS and index not in SKIP_LORA_LAYERS:
                layer = LoRALinear(layer)
            self.proj[name] = layer

    def forward(self, x, rope, mod):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.unbind(1)
        y = self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
        q = self.q_norm(self.proj["q"](y).unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(self.proj["k"](y).unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj["o"](attention(q, k, self.proj["v"](y), rope, self.heads)) * gate_a[:, None]
        y = self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj["ffn_up_gate"](y).chunk(2, -1)
        return x + self.proj["ffn_down"](situ(hidden, gate)) * gate_f[:, None]


class MOSSTransformer(nn.Module):
    """Built directly from a (prefix-stripped) state dict; consumes every key it uses."""

    def __init__(self, sd):
        super().__init__()
        dim, self.latent_channels = sd["video_embedder.weight"].shape
        self.head_dim = sd["layers.0.q_norm.weight"].shape[0]
        heads = dim // self.head_dim
        num_layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("layers."))
        num_text = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("text_embedder.blocks."))

        def linear(name, bias=True):
            return FrozenLinear(sd.pop(name + ".weight"), sd.pop(name + ".bias") if bias else None, False)

        self.video_embedder = linear("video_embedder")
        self.text_proj = linear("text_embedder.proj")
        self.text_blocks = nn.ModuleList([TextBlock(sd, f"text_embedder.blocks.{i}.", heads) for i in range(num_text)])
        self.time_in, self.time_out = linear("time_embedding.0"), linear("time_embedding.2")
        self.shared_block_modulation = linear("shared_block_modulation")
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(Block(sd, f"layers.{i}.", heads, i))
            torch.cuda.empty_cache()
        self.final_norm_video = RMSNorm(sd.pop("final_norm_video.weight"))
        self.final_linear_video = linear("final_linear_video", bias=False)
        self.video_head_modulation = linear("video_head_modulation")
        sd.pop("rope.bands", None)  # derived constant in the official format
        if sd:
            raise ValueError(f"Checkpoint has keys this trainer does not understand: {sorted(sd)[:10]}")
        self.lora_modules = {f"layers.{i}.proj.{name}": m for i, layer in enumerate(self.layers)
                             for name, m in layer.proj.items() if isinstance(m, LoRALinear)}

    def forward(self, x, sigma, context, skip_layers=()):
        """x: [B, C, H, W] normalized latents, sigma: [B] in [0, 1], context: [B, S, text_dim]."""
        batch, _, height, width = x.shape
        half = self.time_in.in_features // 2
        freq = 10000 ** (-torch.arange(half, device=x.device, dtype=torch.float64) / half)
        phase = (sigma.double() * 1000)[:, None] * freq
        embedding = torch.cat((phase.cos(), phase.sin()), -1).float().to(DTYPE)
        time = self.time_out(F.silu(self.time_in(embedding))).float()
        mod = self.shared_block_modulation(time.to(DTYPE)).view(batch, 6, -1)
        head = self.video_head_modulation(time.to(DTYPE)).view(batch, 2, -1)

        video = self.video_embedder(x.flatten(2).transpose(1, 2).to(DTYPE).contiguous())
        rope = rope_table(height, width, context.shape[1], self.head_dim, x.device).to(video.dtype)
        text = self.text_proj(context.to(DTYPE))
        for block in self.text_blocks:
            text = block(text, rope[:, height * width:])
        h = torch.cat((video, text), 1)
        for i, layer in enumerate(self.layers):
            if i in skip_layers:
                continue
            if GRADIENT_CHECKPOINTING and torch.is_grad_enabled():
                h = checkpoint(layer, h, rope, mod, use_reentrant=False)
            else:
                h = layer(h, rope, mod)
        h = self.final_norm_video(h[:, : height * width])
        h = h * (1 + head[:, 1, None]) + head[:, 0, None]
        return self.final_linear_video(h).transpose(1, 2).reshape(batch, -1, height, width)


def load_transformer():
    print(f"Loading transformer from {TRANSFORMER_PATH} ({'fp8' if BASE_FP8 else 'bf16'} base weights)")
    sd = {}
    with safe_open(str(TRANSFORMER_PATH), framework="pt") as f:
        for key in f.keys():
            name = key
            for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer.", "model."):
                if name.startswith(prefix):
                    name = name[len(prefix):]
                    break
            sd[name] = f.get_tensor(key)
    model = MOSSTransformer(sd).eval().requires_grad_(False)
    for m in model.lora_modules.values():
        m.lora_A.requires_grad_(True)
        m.lora_B.requires_grad_(True)
    del sd
    gc.collect()
    return model


def set_multiplier(model, value):
    for m in model.lora_modules.values():
        m.multiplier = value


# =============================================================================
# Text encoder and VAE
# =============================================================================
@torch.no_grad()
def encode_prompts(prompts):
    """Qwen3.5 last hidden state over the chat template, as in the official pipeline. Cached on disk."""
    path = OUTPUT_DIR / "text_embeds.pt"
    cache = torch.load(path, weights_only=True) if path.exists() else {}
    missing = sorted({p for p in prompts if p not in cache})
    if missing:
        from transformers import AutoModel, AutoTokenizer

        print(f"Encoding {len(missing)} prompt(s) with the text encoder on {TEXT_ENCODER_DEVICE} (one-time)")
        tokenizer = AutoTokenizer.from_pretrained(HF_REPO, subfolder="tokenizer")
        encoder = AutoModel.from_pretrained(HF_REPO, subfolder="text_encoder", dtype=torch.bfloat16)
        encoder = encoder.to(TEXT_ENCODER_DEVICE).eval()
        for prompt in missing:
            text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=True)
            inputs = tokenizer(text, return_tensors="pt").to(TEXT_ENCODER_DEVICE)
            cache[prompt] = encoder(**inputs, use_cache=False, return_dict=True).last_hidden_state[0].to(torch.bfloat16).cpu()
        del encoder
        gc.collect()
        torch.save(cache, path)
    return {p: cache[p][None].to(DEVICE) for p in prompts}


def load_vae():
    from diffusers import AutoencoderKLFlux2

    vae = AutoencoderKLFlux2.from_pretrained(HF_REPO, subfolder="vae", torch_dtype=torch.float32)
    return vae.to(DEVICE).eval().requires_grad_(False)


@torch.no_grad()
def vae_encode(vae, pixels):
    """[B, 3, H, W] in [-1, 1] -> MOSS latents [B, 128, H/16, W/16] (FLUX.2 VAE, 2x2 patchify, BN-normalized)."""
    z = vae.encode(pixels.to(DEVICE, torch.float32)).latent_dist.mode()
    b, c, h, w = z.shape
    z = z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)
    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1)
    return (z - mean) / std


@torch.no_grad()
def vae_decode(vae, z):
    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1)
    z = z.float() * std + mean
    b, c, h, w = z.shape
    z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    return vae.decode(z, return_dict=False)[0].clamp(-1, 1)


# =============================================================================
# Data
# =============================================================================
def build_dataset():
    """Returns (items, weights): items are (path, group, strength); weights balance the score folders."""
    entries, unsupported = [], 0
    for group in GROUPS:
        for folder in sorted((DATA_DIR / group).iterdir()):
            if not folder.is_dir():
                continue
            try:
                score = float(folder.name)
            except ValueError:
                print(f"Skipping folder that is not a score: {folder}")
                continue
            for f in folder.iterdir():
                if f.suffix.lower() in IMAGE_EXTS:
                    entries.append((str(f), group, score))
                elif f.is_file():
                    unsupported += 1

    score_min = {g: min(s for _, gg, s in entries if gg == g) for g in GROUPS}
    if not SCORE_MIN_PER_GROUP:
        score_min = {g: min(score_min.values()) for g in GROUPS}

    def short_side(path):
        try:
            with Image.open(path) as im:
                return min(im.size)
        except Exception:
            return 0

    print(f"Scanning {len(entries)} images...")
    with ThreadPoolExecutor(16) as ex:
        sides = list(ex.map(short_side, [e[0] for e in entries]))

    items, bins = [], {}
    too_small = zero_strength = 0
    for (path, group, score), side in zip(entries, sides):
        if side < MIN_SHORT_SIDE:
            too_small += 1
            continue
        strength = max(-1.0, min(1.0, -1 + 2 * (score - score_min[group]) / (SCORE_MAX - score_min[group])))
        if abs(strength) < 1e-6:  # LoRA is off at strength 0, so these images carry no gradient
            zero_strength += 1
            continue
        items.append((path, group, strength))
        bins.setdefault((group, score), []).append(len(items) - 1)

    weights = [0.0] * len(items)
    for group in GROUPS:
        group_bins = {s: idx for (g, s), idx in bins.items() if g == group}
        total = sum(len(idx) ** (1 - BALANCE_POWER) for idx in group_bins.values())
        print(f"\n{group}: score {score_min[group]:g} -> -1, score {SCORE_MAX:g} -> +1")
        print(f"  {'score':>6} {'images':>7} {'strength':>9} {'sampled':>8}")
        for score in sorted(group_bins):
            idx = group_bins[score]
            share = len(idx) ** (1 - BALANCE_POWER) / total
            for i in idx:
                weights[i] = share / len(idx) / len(GROUPS)
            print(f"  {score:6g} {len(idx):7d} {items[idx[0]][2]:+9.3f} {share:8.1%}")
    print(f"\nUsing {len(items)} images. Skipped: {too_small} below {MIN_SHORT_SIDE}px or unreadable, "
          f"{zero_strength} at strength 0, {unsupported} unsupported files (e.g. HEIC).\n")
    return items, weights, score_min


def load_image(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    if w > h * MAX_ASPECT:
        cw = int(h * MAX_ASPECT)
        im = im.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h))
    elif h > w * MAX_ASPECT:
        ch = int(w * MAX_ASPECT)
        im = im.crop((0, (h - ch) // 2, w, (h - ch) // 2 + ch))
    w, h = im.size
    scale = math.sqrt(TRAIN_AREA / (w * h))
    tw, th = max(16, round(w * scale / 16) * 16), max(16, round(h * scale / 16) * 16)
    s = max(tw / w, th / h)
    rw, rh = max(tw, round(w * s)), max(th, round(h * s))
    im = im.resize((rw, rh), Image.LANCZOS)
    left, top = (rw - tw) // 2, (rh - th) // 2
    im = im.crop((left, top, left + tw, top + th))
    if random.random() < FLIP_PROB:
        im = ImageOps.mirror(im)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 127.5 - 1


class SliderDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, group, strength = self.items[i]
        try:
            return load_image(path), group, strength
        except Exception as e:
            print(f"Unreadable image, replacing: {path} ({e})")
            return self[random.randrange(len(self.items))]


class InfiniteWeightedSampler(Sampler):
    def __init__(self, weights, seed):
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.seed = seed

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed)
        while True:
            yield from torch.multinomial(self.weights, 1 << 16, replacement=True, generator=g).tolist()


def sample_sigma():
    u = torch.sigmoid(torch.randn(()))
    return float(TIMESTEP_SHIFT * u / (1 + (TIMESTEP_SHIFT - 1) * u))


# =============================================================================
# Previews (official MOSSImageScheduler sigmas, Euler, CFG with block-22-skipped negative)
# =============================================================================
def moss_sigmas(steps):
    total = 1000

    def grid(count, shift):
        values = torch.linspace(1, shift / (total + shift - 1), count)
        return shift * values / (1 + (shift - 1) * values)

    sigmas = grid(steps, SAMPLE_SHIFT)
    training = grid(total, 1.0).flip(0)
    upper = torch.searchsorted(training, sigmas).clamp(max=total - 1)
    lower = (upper - 1).clamp(min=0)
    nearest = torch.where((sigmas - training[lower]).abs() <= (training[upper] - sigmas).abs(), lower, upper)
    sigmas = torch.unique_consecutive(training[nearest])
    return torch.cat((sigmas, sigmas.new_zeros(1))).tolist()


@torch.no_grad()
def sample_previews(model, vae, embeds, step):
    sigmas = moss_sigmas(SAMPLE_STEPS)
    rows = []
    for prompt in SAMPLE_PROMPTS:
        row = []
        for strength in SAMPLE_MULTIPLIERS:
            set_multiplier(model, strength)
            g = torch.Generator(DEVICE).manual_seed(SAMPLE_SEED)
            x = torch.randn((1, model.latent_channels, SAMPLE_HEIGHT // 16, SAMPLE_WIDTH // 16),
                            generator=g, device=DEVICE, dtype=torch.float32)
            for s, s_next in zip(sigmas[:-1], sigmas[1:]):
                t = torch.full((1,), s, device=DEVICE)
                cond = model(x, t, embeds[prompt]).float()
                uncond = model(x, t, embeds[""], skip_layers=SAMPLE_UNCOND_SKIP_LAYERS).float()
                x = x + (s_next - s) * (uncond + SAMPLE_CFG * (cond - uncond))
            img = (vae_decode(vae, x)[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5
            row.append(Image.fromarray(img.round().clip(0, 255).astype(np.uint8)))
        rows.append(row)
    set_multiplier(model, 0.0)

    label_h = 32
    grid = Image.new("RGB", (SAMPLE_WIDTH * len(SAMPLE_MULTIPLIERS), label_h + SAMPLE_HEIGHT * len(rows)), "white")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(size=22)
    for c, strength in enumerate(SAMPLE_MULTIPLIERS):
        draw.text((c * SAMPLE_WIDTH + 10, 4), f"strength {strength:+.2f}", fill="black", font=font)
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            grid.paste(img, (c * SAMPLE_WIDTH, label_h + r * SAMPLE_HEIGHT))
    path = OUTPUT_DIR / "samples" / f"step_{step:06d}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(path)
    print(f"Saved preview grid {path}")


# =============================================================================
# Saving
# =============================================================================
def save_lora(model, path, step, score_min_info):
    scale = ALPHA / RANK
    tensors = {}
    for name, m in model.lora_modules.items():
        tensors[f"diffusion_model.{name}.lora_A.weight"] = m.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
        tensors[f"diffusion_model.{name}.lora_B.weight"] = (m.lora_B.detach() * scale).to(torch.bfloat16).cpu().contiguous()
    metadata = {
        "format": "pt",
        "name": OUTPUT_NAME,
        "ss_output_name": OUTPUT_NAME,
        "ss_base_model_version": "moss_image",
        "modelspec.architecture": "moss/lora",
        "ss_network_dim": str(RANK),
        "ss_network_alpha": str(RANK),  # ALPHA/RANK is already folded into lora_B
        "training_info": json.dumps({"step": step}),
        "slider": json.dumps({"strength_+1": f"score {SCORE_MAX:g}", "strength_-1": score_min_info,
                              "captions": GROUPS, "base": TRANSFORMER_PATH.name}),
    }
    save_file(tensors, str(path), metadata=metadata)
    print(f"Saved LoRA {path}")


def save_state(model, optimizer, scheduler, step):
    lora = {name: (m.lora_A.detach().cpu(), m.lora_B.detach().cpu()) for name, m in model.lora_modules.items()}
    tmp = OUTPUT_DIR / "train_state.pt.tmp"
    torch.save({"step": step, "lora": lora, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, tmp)
    tmp.replace(OUTPUT_DIR / "train_state.pt")


# =============================================================================
# Training
# =============================================================================
def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    items, weights, score_min = build_dataset()
    score_min_info = {g: f"score {s:g}" for g, s in score_min.items()}
    embeds = encode_prompts([*GROUPS.values(), "", *SAMPLE_PROMPTS])
    vae = load_vae()
    model = load_transformer()

    params = [p for m in model.lora_modules.values() for p in (m.lora_A, m.lora_B)]
    print(f"LoRA: rank {RANK}, {len(model.lora_modules)} modules, {sum(p.numel() for p in params) / 1e6:.1f}M params")
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / WARMUP_STEPS))

    start = 0
    state_path = OUTPUT_DIR / "train_state.pt"
    if RESUME and state_path.exists():
        state = torch.load(state_path, weights_only=True)
        for name, (a, b) in state["lora"].items():
            model.lora_modules[name].lora_A.data.copy_(a)
            model.lora_modules[name].lora_B.data.copy_(b)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = state["step"]
        print(f"Resumed from step {start}")
    if start >= MAX_STEPS:
        print(f"Already at step {start} >= MAX_STEPS ({MAX_STEPS}); nothing to do.")
        return

    loader = DataLoader(SliderDataset(items), batch_size=1, sampler=InfiniteWeightedSampler(weights, SEED + start),
                        num_workers=NUM_WORKERS, persistent_workers=NUM_WORKERS > 0, pin_memory=True)
    data = iter(loader)

    print(f"Training {start} -> {MAX_STEPS} steps, {GRAD_ACCUM} images/step, ~{TRAIN_AREA / 1e6:.2f} MP per image")
    t0, log_loss, log_n = time.time(), 0.0, 0
    torch.cuda.reset_peak_memory_stats()
    for step in range(start, MAX_STEPS):
        for _ in range(GRAD_ACCUM):
            pixels, group, strength = next(data)
            x0 = vae_encode(vae, pixels)
            prompt = "" if random.random() < CAPTION_DROPOUT else GROUPS[group[0]]
            sigma = sample_sigma()
            noise = torch.randn_like(x0)
            xt = (1 - sigma) * x0 + sigma * noise
            set_multiplier(model, float(strength[0]))
            pred = model(xt, torch.full((1,), sigma, device=DEVICE), embeds[prompt])
            loss = F.mse_loss(pred.float(), noise - x0)
            (loss / GRAD_ACCUM).backward()
            log_loss += loss.item()
            log_n += 1
        grad_norm = torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        set_multiplier(model, 0.0)

        done = step + 1
        if done % LOG_EVERY == 0:
            elapsed = time.time() - t0
            per_step = elapsed / (done - start)
            eta = per_step * (MAX_STEPS - done)
            print(f"step {done}/{MAX_STEPS}  loss {log_loss / log_n:.4f}  grad {grad_norm:.3f}  "
                  f"lr {scheduler.get_last_lr()[0]:.2e}  {per_step:.2f}s/step  ETA {eta / 3600:.1f}h  "
                  f"vram {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
            log_loss, log_n = 0.0, 0
        if done % SAVE_EVERY == 0 or done == MAX_STEPS:
            save_lora(model, OUTPUT_DIR / f"{OUTPUT_NAME}_{done:06d}.safetensors", done, score_min_info)
            save_state(model, optimizer, scheduler, done)
        if SAMPLE_EVERY and (done % SAMPLE_EVERY == 0 or done == MAX_STEPS):
            sample_previews(model, vae, embeds, done)

    save_lora(model, OUTPUT_DIR / f"{OUTPUT_NAME}.safetensors", MAX_STEPS, score_min_info)


if __name__ == "__main__":
    main()

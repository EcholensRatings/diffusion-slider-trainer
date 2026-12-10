# diffusion-slider-trainer

Train a **slider LoRA** for [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) from images sorted into folders by score.

Each image's score is mapped onto a LoRA strength between -1 and +1. The LoRA is trained at that strength on that image. Because a LoRA's effect scales linearly with its strength, the only way to fit both ends at once is to learn the direction that separates high scores from low ones. The result is a slider: negative strengths push toward the low-scored images, positive strengths push toward the high-scored ones, and 0 leaves the base model unchanged.

The strength you set in Forge Neo or ComfyUI is the same strength used during training.

## Requirements

- An NVIDIA GPU with CUDA
- About 18 GB of free system RAM for the one-time prompt encoding (the Qwen3.5-9B text encoder runs on the CPU)
- About 20 GB of disk for the Hugging Face downloads (text encoder, tokenizer, FLUX.2 VAE)
- A MOSS-Image transformer checkpoint (`.safetensors`). Official checkpoints (separate q/k/v) and ComfyUI-saved ones (fused qkv) both load.
- Python 3.11 (developed with torch 2.14 + CUDA 13.0, transformers 5.27, diffusers 0.43)

## Setup

```bash
python -m venv venv

# Windows
venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
venv\Scripts\python.exe -m pip install -r requirements.txt

# Linux
venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
venv/bin/python -m pip install -r requirements.txt
```

Put the transformer checkpoint at `model/moss_image_sft_bf16.safetensors`, or point `TRANSFORMER_PATH` at it.

## Dataset layout

One folder per group, with one sub-folder per score. Sub-folder names must be numbers.

```
diffusion-slider-trainer/
├── men/
├── women/
└── model/
    └── moss_image_sft_bf16.safetensors
```

Groups and their captions are set in `GROUPS`:

```python
GROUPS = {
    "men": "a photo of a man",
    "women": "a photo of a woman",
}
```

### How scores become strengths

```
strength = -1 + 2 * (score - score_min) / (SCORE_MAX - score_min)
```

`SCORE_MAX` (default 10) maps to +1, the lowest score maps to -1, and the midpoint maps to 0. With `SCORE_MIN_PER_GROUP = True`, each group uses its own lowest score. Set it to `False` to use the lowest score across all groups.

When the script loads the dataset, it skips:

- **Small images:** anything whose short side is under `MIN_SHORT_SIDE` (448 px), so upscaling blur doesn't leak into the slider.
- **Midpoint images:** anything that lands exactly on strength 0. The LoRA is off at 0, so those images would teach it nothing. For example, if a group's scores run from 5 to 10, its `7.5` folder is skipped.
- **Unsupported formats** such as HEIC.

At startup it prints a table per group with the image count, strength and sampling share of each score, plus how many images it skipped.

### Sampling balance

Score folders are rarely the same size, so each image is drawn with weight `1 / (images with that score) ** BALANCE_POWER`, and the two groups get equal shares. `0` keeps the natural mix, `1` draws every score equally often, and the default `0.5` sits in between.

Images are drawn with replacement. Small score folders get repeated, so watch out for folders with only a handful of images: they'll be seen many times.

## Configuration

Every setting lives in the `# Config` block at the top of `train_moss_slider.py`. There are no command-line flags. The main ones:

| Setting | Default | Meaning |
|---|---|---|
| `TRANSFORMER_PATH` | `model/moss_image_sft_bf16.safetensors` | Base transformer checkpoint |
| `OUTPUT_NAME` | `moss_attractiveness_slider` | File name of the saved LoRA |
| `RANK` / `ALPHA` | 16 / 16 | LoRA rank and scale |
| `LORA_TARGETS` | q, k, v, o, ffn_up_gate, ffn_down | Projections in each block that get a LoRA |
| `TRAIN_AREA` | 512×512 | Pixels per training image (aspect ratio kept, sides multiples of 16) |
| `MAX_STEPS` | 2000 | Optimizer steps |
| `GRAD_ACCUM` | 8 | Images per optimizer step (micro-batch is 1) |
| `LEARNING_RATE` | 1e-4 | AdamW, with `WARMUP_STEPS` linear warmup |
| `CAPTION_DROPOUT` | 0.1 | Share of images trained on the empty prompt, so the CFG negative branch moves with the slider |
| `TIMESTEP_SHIFT` | 3.0 | Shift applied to the logit-normal timestep sampling |
| `BASE_FP8` | True | Store the frozen base weights in fp8 (~4.7 GB instead of ~9.5 GB) |
| `GRADIENT_CHECKPOINTING` | True | Trade compute for VRAM |
| `SAVE_EVERY` / `SAMPLE_EVERY` | 250 / 250 | Checkpoint and preview interval in steps |

A run draws `MAX_STEPS × GRAD_ACCUM` images (16,000 with the defaults). To draw roughly as many images as the dataset holds, set `MAX_STEPS` to about `usable images / GRAD_ACCUM`.

## Training

Run from the repo folder:

```bash
venv\Scripts\python.exe train_moss_slider.py   # Windows
venv/bin/python train_moss_slider.py           # Linux
```

The first run downloads the text encoder and VAE from `OpenMOSS-Team/MOSS-Image-Base`, encodes the captions and preview prompts once on the CPU, and caches them in `output/text_embeds.pt`. Later runs skip that step unless you add new prompts.

Every `LOG_EVERY` steps the script prints the loss, gradient norm, learning rate, seconds per step, ETA and peak VRAM.

### Resuming

With `RESUME = True`, the script continues from `output/train_state.pt` if that file exists. To start over, delete it. To train for longer, raise `MAX_STEPS` and run the script again.

## Output

Everything goes to `output/`:

| File | Contents |
|---|---|
| `<OUTPUT_NAME>_<step>.safetensors` | LoRA checkpoint every `SAVE_EVERY` steps |
| `<OUTPUT_NAME>.safetensors` | Final LoRA |
| `samples/step_<step>.png` | Preview grid: each `SAMPLE_PROMPTS` entry at each `SAMPLE_MULTIPLIERS` strength (-1 to +1) |
| `train_state.pt` | LoRA, optimizer and scheduler state for resuming |
| `text_embeds.pt` | Cached prompt embeddings |

A LoRA is about 69 MB at rank 16, and its size grows in proportion to `RANK`.

## Using the LoRA

The keys follow ai-toolkit's MOSS layout:

```
diffusion_model.layers.N.proj.{q,k,v,o,ffn_up_gate,ffn_down}.lora_A.weight
diffusion_model.layers.N.proj.{q,k,v,o,ffn_up_gate,ffn_down}.lora_B.weight
```

The file has no alpha tensor, because `ALPHA / RANK` is already folded into `lora_B`. Forge Neo and ComfyUI load this format on both fused-qkv and split-qkv checkpoints.

Load it as a normal LoRA and use the strength as the slider: around `-1` pulls toward the lowest scores, `0` is the base model, and around `+1` pulls toward the highest. Values outside that range extrapolate and may break down.

The file's metadata records which score maps to each end, the group captions and the base checkpoint name.

## Notes

- Block 22 gets no LoRA (`SKIP_LORA_LAYERS`). MOSS skips that block in the CFG negative branch, and ai-toolkit's MOSS LoRAs leave it out too.
- Previews use the official MOSS sampling setup: its scheduler sigmas with shift 5, Euler steps, and CFG with block 22 skipped in the negative branch.

## Credits and license

The MOSS-Image transformer code is a port of OpenMOSS's reference `pipeline_moss_image.py` (Apache-2.0). This repository is released under the [MIT License](LICENSE).

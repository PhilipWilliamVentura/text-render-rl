"""Sana as an RL policy: load it, add LoRA, encode prompts, predict velocities, sample.

We do not use SanaPipeline.__call__ for sampling. It runs a DPM-Solver scheduler, and RL
needs our own SDE steps (rl/sde.py) so every step has a log-probability. Baseline and
trained models are both evaluated with the same Euler ODE sampler below, so the
comparison is fair.
"""
import inspect

import torch
from diffusers import SanaPipeline
from peft import LoraConfig, PeftModel, get_peft_model

from rl.sde import ode_step, sde_step, sigma_schedule

DEFAULT_MODEL = "Efficient-Large-Model/Sana_600M_512px_diffusers"
LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]  # self- and cross-attention projections


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device):
    """bf16 where the GPU supports it (Ampere and newer, so not the RTX 2060), else fp16."""
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def load_pipeline(model_id=DEFAULT_MODEL, device=None, dtype=None, text_encoder=True):
    device = device or pick_device()
    dtype = dtype or pick_dtype(device)
    kwargs = {} if text_encoder else {"text_encoder": None, "tokenizer": None}
    pipe = SanaPipeline.from_pretrained(model_id, variant="fp16", torch_dtype=dtype, **kwargs)
    pipe.vae.to(torch.float32)  # the DC-AE decoder overflows in fp16
    pipe.to(device)
    pipe.vae.to(torch.float32)
    pipe.set_progress_bar_config(disable=True)
    pipe.transformer.requires_grad_(False)  # only LoRA adapters (added later) will train
    if pipe.text_encoder is not None:
        pipe.text_encoder.requires_grad_(False)
    return pipe


def add_lora(transformer, rank=32, alpha=64, path=None, trainable=True):
    """Wrap the transformer with LoRA adapters. Only the adapters will get gradients."""
    if path:
        model = PeftModel.from_pretrained(transformer, path, is_trainable=trainable)
    else:
        model = get_peft_model(transformer, LoraConfig(r=rank, lora_alpha=alpha, init_lora_weights="gaussian", target_modules=LORA_TARGETS))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # keep trainable weights in fp32 for stable Adam updates
    return model


def default_instruction(pipe):
    """The long system instruction SanaPipeline prepends to every prompt by default."""
    return inspect.signature(pipe.__call__).parameters["complex_human_instruction"].default


@torch.no_grad()
def encode(pipe, prompts, max_sequence_length=300):
    """Returns (embeds, mask) for the prompts and (neg_embeds, neg_mask) for the empty prompt."""
    embeds, mask, neg, neg_mask = pipe.encode_prompt(
        prompts, do_classifier_free_guidance=True, negative_prompt="", device=pipe._execution_device,
        max_sequence_length=max_sequence_length, complex_human_instruction=default_instruction(pipe),
    )
    return embeds, mask, neg[:1], neg_mask[:1]


def velocity(transformer, x, sigma, cond, guidance=4.5):
    """Predict the flow velocity, with classifier-free guidance.

    cond: dict with embeds/mask (per sample) and neg/neg_mask (one row, broadcast).
    sigma: shape (B,). Sana's transformer takes timestep = sigma * 1000.
    Returns float32 velocities.
    """
    dtype = next(p for p in transformer.parameters() if not p.requires_grad).dtype  # the frozen base weights
    b = x.shape[0]
    t = (sigma * 1000).to(x.device)
    if guidance > 1:
        emb = torch.cat([cond["neg"].expand(b, -1, -1), cond["embeds"]])
        mask = torch.cat([cond["neg_mask"].expand(b, -1), cond["mask"]])
        out = transformer(torch.cat([x, x]).to(dtype), encoder_hidden_states=emb.to(dtype), encoder_attention_mask=mask,
                          timestep=torch.cat([t, t]), return_dict=False)[0].float()
        uncond, text = out.chunk(2)
        return uncond + guidance * (text - uncond)
    return transformer(x.to(dtype), encoder_hidden_states=cond["embeds"].to(dtype), encoder_attention_mask=cond["mask"],
                       timestep=t, return_dict=False)[0].float()


def initial_noise(seeds, shape, device):
    """Starting noise made on the CPU from fixed seeds, so it is identical on Mac, 2060 and 4090."""
    return torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(int(s))) for s in seeds]).to(device)


def latent_shape(pipe, resolution):
    f = 2 ** (len(pipe.vae.config.encoder_block_out_channels) - 1)
    return (pipe.transformer.config.in_channels, resolution // f, resolution // f)


@torch.no_grad()
def sample(transformer, cond, x, num_steps, shift=3.0, guidance=4.5, noise_level=None, generator=None):
    """Run the sampler from noise x. noise_level=None is the deterministic ODE (for eval).

    With a noise_level, also returns the trajectory GRPO needs: the latent before each step,
    the latent after it, and the step's log-probability.
    """
    sig = sigma_schedule(num_steps, shift, device=x.device)
    xs, nexts, logps = [], [], []
    for i in range(num_steps):
        s = sig[i].expand(x.shape[0])
        v = velocity(transformer, x, s, cond, guidance)
        if noise_level is None:
            x = ode_step(x.float(), v, sig[i], sig[i + 1])
            continue
        nxt, logp, _, _ = sde_step(x, v, sig[i].view(1, 1, 1, 1), sig[i + 1].view(1, 1, 1, 1), sig[1].item(), noise_level, generator=generator)
        xs.append(x.float())
        nexts.append(nxt)
        logps.append(logp)
        x = nxt
    if noise_level is None:
        return x
    return x, torch.stack(xs, 1), torch.stack(nexts, 1), torch.stack(logps, 1), sig


def step_logprob(transformer, x, nxt, sig, j, cond, guidance, noise_level):
    """Recompute step j's log-probability under the current weights (with gradients)."""
    s = sig[j].expand(x.shape[0])
    v = velocity(transformer, x, s, cond, guidance)
    _, logp, mean, std = sde_step(x, v, sig[j].view(1, 1, 1, 1), sig[j + 1].view(1, 1, 1, 1), sig[1].item(), noise_level, prev=nxt)
    return logp, mean, std


@torch.no_grad()
def decode(pipe, latents):
    images = pipe.vae.decode(latents.float() / pipe.vae.config.scaling_factor, return_dict=False)[0]
    return pipe.image_processor.postprocess(images, output_type="pil")

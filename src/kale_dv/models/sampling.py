"""Differentiable one-step FLUX sampling and decoding for cached teacher latents."""
import torch


def sample_one_step(pipe, captions, seeds, *, device, size, timestep, sigma, text_len=512):
    """Generate one RGB image per caption with one transformer evaluation (text_len = Qwen3 context length)."""
    batch = len(captions)
    transformer = pipe.transformer
    with torch.no_grad():
        prompt, text_ids = pipe.encode_prompt(prompt=list(captions), device=device, max_sequence_length=text_len)
        generators = [torch.Generator(device=device).manual_seed(int(seed)) for seed in seeds]
        latent, image_ids = pipe.prepare_latents(
            batch, transformer.config.in_channels // 4, size, size, prompt.dtype, device, generators
        )

    # Keep the nominal time in fp32 at entry, with bf16 matrix multiplies.
    time = torch.full((batch,), timestep / 1000., device=device, dtype=torch.float32)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        velocity = transformer(
            hidden_states=latent.float(), timestep=time, encoder_hidden_states=prompt,
            txt_ids=text_ids, img_ids=image_ids, guidance=None, return_dict=False
        )[0]

    tokens = latent.float() - sigma * velocity.float()
    side = size // (2 * pipe.vae_scale_factor)
    grid = tokens.transpose(1, 2).reshape(batch, -1, side, side)
    return decode_grid(pipe.vae, grid)


def decode_grid(vae, grid):
    """Decode normalized FLUX.2 patch-grid latents in raster order to RGB in [0,1]."""
    grid = grid.to(dtype=vae.dtype)
    std = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt()
    grid = grid * std.view(1, -1, 1, 1) + vae.bn.running_mean.view(1, -1, 1, 1)
    b, channels, h, w = grid.shape
    raw = grid.reshape(b, channels // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3)
    return decode_latent(vae, raw.reshape(b, channels // 4, 2 * h, 2 * w))


def decode_latent(vae, raw):
    rgb = vae.decode(raw.to(dtype=vae.dtype), return_dict=False)[0]
    return (rgb.float() * .5 + .5).clamp(0., 1.)

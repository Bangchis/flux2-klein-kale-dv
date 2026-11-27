"""FLUX.2 klein one-step LoRA and frozen FD image towers. Heavy imports are lazy."""
import os
from pathlib import Path
import sys

import torch
from torch import nn

from kale import joint_features


BASE = "black-forest-labs/FLUX.2-klein-base-4B"
SIGLIP = "google/siglip2-so400m-patch16-256"
IMAGE_TOWERS = [("vit_so400m_patch16_siglip_256.v2_webli", 256),
                ("vit_large_patch16_224.mae", 224), ("inception", 299)]
LORA_TARGETS = ["to_k", "to_q", "to_v", "to_out.0", "to_qkv_mlp_proj"]


class ImageFeatures(nn.Module):
    def __init__(self, device, fp32=True):
        super().__init__()
        if "FD_LOSS_ROOT" in os.environ:
            sys.path.insert(0, str(Path(os.environ["FD_LOSS_ROOT"]).resolve()))
        from frechet_distance.repr_models import load_repr_model
        self.towers = nn.ModuleList([load_repr_model(name, device=device, target_size=size)[0]
                                     for name, size in IMAGE_TOWERS])
        self.eval().requires_grad_(False)
        self.fp32 = fp32

    def forward(self, pixels, text, text_weight):
        with torch.autocast(pixels.device.type, dtype=torch.bfloat16, enabled=not self.fp32):
            blocks = [tower(pixels.float())[0] for tower in self.towers]
        return joint_features(blocks, text, text_weight)


@torch.no_grad()
def encode_text(captions, device, batch=64):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SIGLIP)
    model = AutoModel.from_pretrained(SIGLIP).text_model.eval().to(device)
    unique = list(dict.fromkeys(captions))
    encoded = []
    for i in range(0, len(unique), batch):
        inputs = tok(unique[i:i + batch], padding="max_length", truncation=True,
                     max_length=model.config.max_position_embeddings, return_tensors="pt")
        out = model(**inputs.to(device)).pooler_output
        encoded.append(out.float().cpu())
    lookup = {s: i for i, s in enumerate(unique)}
    return torch.cat(encoded)[[lookup[s] for s in captions]]


class Student:
    """One transformer evaluation. Only the injected adapter has trainable parameters."""
    def __init__(self, device, base=BASE, seed=0, size=512, timestep=999, sigma=1.0):
        from diffusers import Flux2KleinPipeline
        from peft import LoraConfig
        self.device = torch.device(device)
        self.size, self.timestep, self.sigma = size, timestep, sigma
        self.pipe = Flux2KleinPipeline.from_pretrained(base, torch_dtype=torch.bfloat16).to(device)
        self.net = self.pipe.transformer
        for module in (self.net, self.pipe.vae, self.pipe.text_encoder):
            module.eval().requires_grad_(False)
        torch.manual_seed(seed)
        self.net.add_adapter(LoraConfig(r=96, lora_alpha=192, target_modules=LORA_TARGETS,
                                        lora_dropout=0., init_lora_weights=True))
        for p in self.net.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        self.net.enable_gradient_checkpointing()
        self.net.train()

    def parameters(self):
        return [p for p in self.net.parameters() if p.requires_grad]

    def adapter_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.net.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def load_adapter(self, state):
        params = {n: p for n, p in self.net.named_parameters() if p.requires_grad}
        if params.keys() != state.keys():
            raise ValueError("Checkpoint has different LoRA targets")
        for n, p in params.items():
            p.copy_(state[n])

    def __call__(self, captions, seeds):
        n = len(captions)
        with torch.no_grad():
            prompt, text_ids = self.pipe.encode_prompt(prompt=list(captions), device=self.device)
            rng = [torch.Generator(device=self.device).manual_seed(int(s)) for s in seeds]
            latent, img_ids = self.pipe.prepare_latents(n, self.net.config.in_channels // 4,
                self.size, self.size, prompt.dtype, self.device, rng)
        t = torch.full((n,), self.timestep / 1000., device=self.device, dtype=torch.float32)
        # Diffusers casts time to the input dtype before scaling it by 1000.
        # Keep 0.999 in fp32 at entry and use bf16 for the actual matrix multiplies.
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            velocity = self.net(hidden_states=latent.float(), timestep=t, encoder_hidden_states=prompt,
                                txt_ids=text_ids, img_ids=img_ids, guidance=None, return_dict=False)[0]
        tokens = latent.float() - self.sigma * velocity.float()
        side = self.size // (2 * self.pipe.vae_scale_factor)
        grid = tokens.transpose(1, 2).reshape(n, -1, side, side)
        return decode_grid(self.pipe.vae, grid)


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

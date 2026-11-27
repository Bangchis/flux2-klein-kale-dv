"""One-step FLUX.2 klein student, LoRA parameters and VAE decoding."""
import torch


BASE = "black-forest-labs/FLUX.2-klein-base-4B"
LORA_TARGETS = ["to_k", "to_q", "to_v", "to_out.0", "to_qkv_mlp_proj"]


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

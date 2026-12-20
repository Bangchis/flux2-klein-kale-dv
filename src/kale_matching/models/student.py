"""One-step FLUX.2 klein student, LoRA initialization and adapter weights."""
import torch

from .sampling import decode_grid, decode_latent, sample_one_step


BASE = "black-forest-labs/FLUX.2-klein-base-4B"
FOUR_STEP = "black-forest-labs/FLUX.2-klein-4B"
LORA_TARGETS = ["to_k", "to_q", "to_v", "to_out.0", "to_qkv_mlp_proj"]


class Student:
    """One transformer evaluation. Only the injected adapter has trainable parameters, or with full=True
    the whole fp32 transformer (paper iRDM: klein-4B, t=1, Qwen3 context 48)."""
    def __init__(self, device, base=BASE, seed=0, size=512, timestep=999, sigma=1.0, full=False, text_len=512):
        from diffusers import Flux2KleinPipeline
        from peft import LoraConfig
        self.device = torch.device(device)
        self.size, self.timestep, self.sigma, self.text_len = size, timestep, sigma, text_len
        self.pipe = Flux2KleinPipeline.from_pretrained(base, torch_dtype=torch.bfloat16).to(device)
        self.net = self.pipe.transformer
        for module in (self.net, self.pipe.vae, self.pipe.text_encoder):
            module.eval().requires_grad_(False)
        if full:
            self.net.requires_grad_(True)
        else:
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
        return sample_one_step(self.pipe, captions, seeds, device=self.device, size=self.size,
                               timestep=self.timestep, sigma=self.sigma, text_len=self.text_len)

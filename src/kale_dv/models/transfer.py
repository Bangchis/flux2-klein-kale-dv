"""Pilot student adapters. Imports are lazy so FLUX and CPU jobs need no extra weights."""
import torch

from .student import Student

SD35 = "stabilityai/stable-diffusion-3.5-medium"


def noise(seeds, shape, device, dtype):
    return torch.stack([torch.randn(shape, device=device, dtype=dtype,
                        generator=torch.Generator(device=device).manual_seed(int(s))) for s in seeds])


class SD35Student(Student):
    """One rectified-flow Euler jump at sigma=1 with SD3 latent scaling."""
    def __init__(self, device, base, seed):
        from diffusers import StableDiffusion3Pipeline
        from peft import LoraConfig
        self.device = device
        self.pipe = StableDiffusion3Pipeline.from_pretrained(base, torch_dtype=torch.bfloat16).to(device)
        self.net = self.pipe.transformer
        for module in (self.net, self.pipe.vae, self.pipe.text_encoder,
                       self.pipe.text_encoder_2, self.pipe.text_encoder_3):
            if module is not None:
                module.requires_grad_(False).eval()
        torch.manual_seed(seed)
        self.net.add_adapter(LoraConfig(r=96, lora_alpha=192, lora_dropout=0.,
                                       target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
        for p in self.parameters():
            p.data = p.data.float()
        self.net.enable_gradient_checkpointing()
        self.net.train()

    def __call__(self, captions, seeds):
        with torch.no_grad():
            ctx, _, pooled, _ = self.pipe.encode_prompt(
                prompt=captions, prompt_2=None, prompt_3=None, device=self.device,
                do_classifier_free_guidance=False, max_sequence_length=256)
        side = 512 // self.pipe.vae_scale_factor
        z = noise(seeds, (self.net.config.in_channels, side, side), self.device, self.net.dtype)
        t = torch.full((len(z),), 1000., device=self.device)
        v = self.net(hidden_states=z, timestep=t, encoder_hidden_states=ctx,
                     pooled_projections=pooled, return_dict=False)[0]
        vae = self.pipe.vae
        clean = (z - v) / vae.config.scaling_factor + (vae.config.shift_factor or 0.)
        return (vae.decode(clean.to(vae.dtype), return_dict=False)[0].float() / 2 + .5).clamp(0, 1)


class ImageNetStudent:
    """Use the pinned RDM pMF-H network and fail closed on missing generator weights."""
    def __init__(self, device, base, seed):
        from rdm.representation.models import convert_pmf_checkpoint, pMFDenoiser_models
        from rdm.representation.generators.pmfh_generator import PMFHGenerator
        state = torch.load(base, map_location="cpu", weights_only=True)
        if state.get("current_step") == 4000 and state.get("samples_seen") == 20480000:
            raise ValueError("The released iRDM endpoint is for evaluation only")
        torch.manual_seed(seed)
        self.net = pMFDenoiser_models["pMF_H"](img_size=256, num_classes=1000, noise_scale=2.,
                                               rope_2d=True, learned_pe=True, disable_v_head=True)
        self.net.load_state_dict(convert_pmf_checkpoint(state.get("model", state)), strict=True)
        self.net.to(device)
        self.device = device
        self.generator = PMFHGenerator(self.net, dict(num_steps=1, cfg=7., t_min=.2, t_max=.6))

    def parameters(self):
        return [p for p in self.net.parameters() if p.requires_grad]

    def __call__(self, classes, seeds):
        z = noise(seeds, (3, 256, 256), self.device, torch.float32)
        return self.generator.sample(z, torch.tensor(classes, dtype=torch.long, device=self.device))

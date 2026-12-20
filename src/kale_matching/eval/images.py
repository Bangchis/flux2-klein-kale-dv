"""Image generation and cached teacher decoding for evaluation."""
from contextlib import contextmanager

import torch

from kale_matching.data.artifacts import adapter_hash, read
from kale_matching.data.cache import teacher_input
from kale_matching.models.sampling import decode_grid, decode_latent
from kale_matching.models.student import BASE, Student


def save_image(path, x):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (x.detach().float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    temp = path.with_suffix(".tmp")
    Image.fromarray(arr).save(temp, format="PNG")
    temp.replace(path)


class Images:
    def __init__(self, label, pool, device):
        self.label = label
        self.device = device
        self.student = self.teacher = self.vae = None
        self.hours, self.grad_images = 0., 0
        self.identity = label
        if label == "four-step":
            from diffusers import Flux2KleinPipeline
            self.teacher = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B",
                           torch_dtype=torch.bfloat16).to(device)
        elif label != "teacher25":
            state = None if label == "initial" else read(label)
            if pool.get("panel_only") and (state is None or state["config"]["arm"] != "irdm_paper"):
                raise ValueError("This lightweight pool only supports panel checkpoints")
            if state is not None and state["config"]["arm"] == "irdm_paper":
                # Paper-trainer checkpoint (full DiT, or LoRA adapter): its own reference and base, no pool.
                c = state["config"]
                self.hours, self.grad_images = state["gpu_hours"], state["images_with_grad"]
                if c.get("backbone") == "sd35":
                    from kale_matching.models.transfer import SD35Student
                    self.student = SD35Student(device, c["base"], c["seed"])
                elif c.get("backbone") == "imagenet":
                    raise ValueError("Run RDM eval-imagenet on the exported model")
                else:
                    self.student = Student(device, base=c["base"], seed=c["seed"], timestep=c["timestep"],
                                           full=not c.get("lora"), text_len=c["text_len"])
                if c.get("lora"):
                    self.student.load_adapter(state["adapter"])
                    self.identity = adapter_hash(self.student.adapter_state())
                else:
                    self.student.net.load_state_dict(state["transformer"])
                self.student.net.eval()
                return
            if state is not None:
                # iRDM checkpoints use no pool, so they carry no pool_id.
                if state["config"]["artifact_id"] != pool["artifact_id"] or \
                        state["config"].get("pool_id", pool["pool_id"]) != pool["pool_id"]:
                    raise ValueError("Checkpoint and reference/pool provenance mismatch")
                self.hours = state["gpu_hours"]
                self.grad_images = state["images_with_grad"]
            self.student = Student(device, base=pool["base"], seed=pool["seed"], sigma=pool["sigma"])
            if state:
                self.student.load_adapter(state["adapter"])
            self.student.net.eval()
            self.identity = adapter_hash(self.student.adapter_state())

    @contextmanager
    def offload(self):
        modules = [self.student.pipe if self.student else None, self.teacher, self.vae]
        on_gpu = [m for m in modules if m is not None and torch.device(self.device).type == "cuda"]
        for m in on_gpu:
            m.to("cpu")
        if on_gpu:
            torch.cuda.empty_cache()
        try:
            yield
        finally:
            for m in on_gpu:
                m.to(self.device)

    def reference(self, rows, root):
        features = []
        for row in rows:
            kind, data = teacher_input(row, root)
            if kind != "rgb":
                if self.vae is None:
                    from diffusers import AutoencoderKLFlux2
                    self.vae = AutoencoderKLFlux2.from_pretrained(BASE, subfolder="vae",
                               torch_dtype=torch.bfloat16).to(self.device).eval()
                decode = decode_grid if kind == "flux_grid" else decode_latent
                data = decode(self.vae, data[None].to(self.device))[0]
            features.append(data.to(self.device))
        return torch.stack(features)

    def generate(self, captions, seeds):
        if self.student is not None:
            return self.student(captions, seeds)
        if self.teacher is None:
            from diffusers import Flux2KleinPipeline
            self.teacher = Flux2KleinPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16).to(self.device)
        four = self.label == "four-step"
        rng = [torch.Generator(device=self.device).manual_seed(int(s)) for s in seeds]
        return self.teacher(prompt=captions, height=512, width=512, generator=rng,
                            num_inference_steps=4 if four else 25, guidance_scale=1. if four else 4.,
                            output_type="pt").images

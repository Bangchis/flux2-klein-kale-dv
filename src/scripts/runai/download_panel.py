"""Pre-download the paper's 10-encoder training panel into HF_HOME (pods run offline)."""
import timm, traceback
from huggingface_hub import snapshot_download
for n in ["convnextv2_base.fcmae_ft_in22k_in1k", "vit_large_patch14_clip_224.openai", "vit_large_patch16_dinov3.lvd1689m",
          "vit_pe_core_large_patch14_336.fb", "aimv2_huge_patch14_224.apple_pt", "vit_large_patch16_224.mae",
          "vit_so400m_patch16_siglip_256.v2_webli"]:
    try:
        m = timm.create_model(n, pretrained=True, num_classes=0)
        print("OK", n, m.num_features, getattr(m, "global_pool", None), getattr(m, "num_prefix_tokens", None), flush=True)
    except Exception:
        print("FAIL", n); traceback.print_exc()
try:
    print("OK webssl", snapshot_download("facebook/webssl-dino1b-full2b-224"), flush=True)
except Exception:
    print("FAIL webssl"); traceback.print_exc()

"""Step 0: pretrained weights (timm on Hugging Face, Apache-2.0) to /scratch, for compute nodes without internet."""
import os

import requests

import config as C

NAMES = ['vit_base_patch14_reg4_dinov2.lvd142m', 'vit_small_patch14_reg4_dinov2.lvd142m', 'convnext_tiny.fb_in22k_ft_in1k',
         'convnext_small.fb_in22k_ft_in1k']
os.makedirs(f'{C.WORK}/models/pretrained', exist_ok=True)
for n in NAMES:
    out = f'{C.WORK}/models/pretrained/{n}.safetensors'
    if os.path.exists(out):
        continue
    with requests.get(f'https://huggingface.co/timm/{n}/resolve/main/model.safetensors', stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(out + '.part', 'wb') as f:
            for b in r.iter_content(1 << 20):
                f.write(b)
    os.replace(out + '.part', out); print('Saved', out, os.path.getsize(out), flush=True)

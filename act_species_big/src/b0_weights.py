"""Pretrained weights (timm on Hugging Face) and the plant photos: everything compute nodes can't fetch themselves.  b0_weights.py"""
import os, requests
W = '/scratch/xe2/cb8590/act_species_big/models/pretrained'; os.makedirs(W, exist_ok=True)
for n in ('convnext_base.fb_in22k_ft_in1k', 'convnext_large.fb_in22k_ft_in1k', 'convnext_base.fb_in22k_ft_in1k_384', 'vit_large_patch14_reg4_dinov2.lvd142m', 'mobilenetv3_large_100.miil_in21k_ft_in1k', 'efficientnet_b0.ra_in1k'):
    o = f'{W}/{n}.safetensors'
    if os.path.exists(o):
        continue
    with requests.get(f'https://huggingface.co/timm/{n}/resolve/main/model.safetensors', stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(o + '.part', 'wb') as f:
            for b in r.iter_content(1 << 20):
                f.write(b)
    os.replace(o + '.part', o); print('Saved', n, os.path.getsize(o) // 10**6, 'MB', flush=True)

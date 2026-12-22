"""Throughput of the pretrained networks on one V100 (images per second, 224 px, mixed precision): used to size the GPU jobs."""
import time

import timm
import torch

import config as C

for n, bs in (('convnext_tiny.fb_in22k_ft_in1k', 128), ('convnext_small.fb_in22k_ft_in1k', 96), ('vit_small_patch14_reg4_dinov2.lvd142m', 128), ('vit_base_patch14_reg4_dinov2.lvd142m', 96)):
    kw = dict(img_size=224) if 'vit' in n else {}
    m = timm.create_model(n, pretrained=True, num_classes=0, pretrained_cfg_overlay=dict(file=f'{C.WORK}/models/pretrained/{n}.safetensors'), **kw).cuda()
    x = torch.randn(bs, 3, 224, 224).cuda(); opt = torch.optim.AdamW(m.parameters(), 1e-5); sc = torch.cuda.amp.GradScaler()
    for mode in ('train', 'infer'):
        torch.cuda.synchronize(); t = time.time()
        for i in range(12):
            if i == 2:
                torch.cuda.synchronize(); t = time.time()
            with torch.autocast('cuda', dtype=torch.float16), torch.set_grad_enabled(mode == 'train'):
                y = m(x).float().pow(2).mean()
            if mode == 'train':
                opt.zero_grad(); sc.scale(y).backward(); sc.step(opt); sc.update()
        torch.cuda.synchronize(); print(n, mode, round(bs * 10 / (time.time() - t)), 'img/s', round(torch.cuda.max_memory_allocated() / 1e9, 1), 'GB', flush=True)

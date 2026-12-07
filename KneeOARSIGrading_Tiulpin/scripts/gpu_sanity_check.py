"""
gpu_sanity_check.py
-------------------
Dataset-free isolation test for the "frozen at net(inputs)" hang.

It builds the SAME backbone the training uses (seresnet50 when run with
--se True --backbone_depth 50) and pushes a single random batch through it on
the GPU.  No dataset / no metadata required.

If THIS hangs, the problem is the CUDA/cuDNN environment (GPU first-kernel
launch), NOT the kl_only logic — the backbone forward here is identical to the
one used by both train_patient_aware.py and train_kl_only.py.

Usage:
    python scripts/gpu_sanity_check.py --backbone_depth 50 --se True
    python scripts/gpu_sanity_check.py --backbone_depth 18            # tiny resnet18
    python scripts/gpu_sanity_check.py --backbone_depth 18 --no_cudnn # disable cuDNN
"""

import argparse
import time

import torch
from termcolor import colored

from oarsigrading.training.model import OARSIGradingNet


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--backbone_depth', type=int, default=50)
    p.add_argument('--se', type=lambda x: x.lower() == 'true', default=False)
    p.add_argument('--dw', type=lambda x: x.lower() == 'true', default=False)
    p.add_argument('--pretrained', type=lambda x: x.lower() == 'true', default=True)
    p.add_argument('--bs', type=int, default=32)
    p.add_argument('--crop_size', type=int, default=300)
    p.add_argument('--no_cudnn', action='store_true',
                   help='Disable cuDNN entirely (use this to test if cuDNN is the culprit).')
    p.add_argument('--cudnn_benchmark', action='store_true',
                   help='Enable cudnn.benchmark autotuning.')
    return p.parse_args()


def main():
    args = parse()

    print(colored('====> ', 'cyan') + f'CUDA available: {torch.cuda.is_available()}')
    if not torch.cuda.is_available():
        raise SystemExit('No CUDA device visible. Check CUDA_VISIBLE_DEVICES / drivers.')

    print(colored('====> ', 'cyan') + f'Device: {torch.cuda.get_device_name(0)}')
    print(colored('====> ', 'cyan') + f'torch {torch.__version__} / cuda {torch.version.cuda}')

    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
        print(colored('====> ', 'yellow') + 'cuDNN DISABLED')
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    print(colored('====> ', 'cyan') + f'cudnn.enabled={torch.backends.cudnn.enabled} '
          f'cudnn.benchmark={torch.backends.cudnn.benchmark}')

    # 1) Bare CUDA op — does the GPU respond at all?
    print(colored('====> ', 'blue') + 'Step 1: tiny CUDA tensor op...')
    t0 = time.time()
    x = torch.randn(8, 8, device='cuda')
    y = (x @ x).sum()
    torch.cuda.synchronize()
    print(colored('====> ', 'green') + f'   OK ({time.time()-t0:.2f}s), result={y.item():.3f}')

    # 2) Build the KL-only model (single head) on GPU
    print(colored('====> ', 'blue') + 'Step 2: building OARSIGradingNet (kl_only=True)...')
    t0 = time.time()
    net = OARSIGradingNet(
        bb_depth=args.backbone_depth, dropout=0.5, cls_bnorm=False,
        se=args.se, dw=args.dw, pretrained=args.pretrained, kl_only=True,
    ).to('cuda')
    net.eval()
    print(colored('====> ', 'green') + f'   built in {time.time()-t0:.2f}s')

    # 3) Single forward with a random batch (no dataset needed)
    print(colored('====> ', 'blue') +
          f'Step 3: forward pass [{args.bs}, 3, {args.crop_size}, {args.crop_size}]...')
    inp = torch.randn(args.bs, 3, args.crop_size, args.crop_size, device='cuda')
    t0 = time.time()
    with torch.no_grad():
        out = net(inp)
    torch.cuda.synchronize()
    print(colored('====> ', 'green') +
          f'   FORWARD OK in {time.time()-t0:.2f}s — output head shape: {out[0].shape}')

    print(colored('====> ', 'magenta') +
          'SUCCESS: the GPU/backbone forward works. If full training still hangs, '
          'the issue is data-loading related, not the model.')


if __name__ == '__main__':
    main()

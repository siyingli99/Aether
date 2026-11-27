"""Fine-tune the released Difix refiner on AETHER render/real pairs.

Runs in the ``aether`` environment (its diffusers 0.25.1 / peft 0.9.0 /
transformers 4.38.0 are the versions Difix3D pins) with the official Difix3D
training code (``third_party/Difix3D_train``) on ``sys.path``::

    python aether/refine/finetune_difix.py \
        --pairs data/difix_pairs/pairs.json --out outputs/difix_ft/run1 --steps 2000

Starts from ``nvidia/difix`` (UNet and the VAE with its skip-connection
LoRA), not from SD-Turbo, then trains with Difix's own losses: L2 + LPIPS,
plus the VGG Gram loss after ``--gram-warmup`` steps.  Before training and
at the end it reports LPIPS / PSNR against the real image on the test split
for the raw render, the released model and the fine-tuned one.  The result
is exported in the released diffusers layout (``<out>/diffusers``), which
AETHER's refiner loads with ``refine.model: <out>/diffusers``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
DIFIX_SRC = ROOT / "third_party" / "Difix3D_train" / "src"


def released_snapshot(name: str) -> Path:
    from huggingface_hub import snapshot_download
    p = Path(name)
    return p if p.is_dir() else Path(snapshot_download(name, local_files_only=True))


def load_image(path: str, size: tuple[int, int]) -> torch.Tensor:
    from PIL import Image
    import torchvision.transforms.functional as TF
    img = Image.open(path).convert("RGB").resize((size[1], size[0]), Image.LANCZOS)
    return TF.normalize(TF.to_tensor(img), [0.5], [0.5])          # [-1, 1]


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = F.mse_loss((a + 1) / 2, (b + 1) / 2).item()
    return 10 * math.log10(1.0 / max(mse, 1e-10))


def edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Preserve target edge location; no detector labels or planner supervision."""
    return .5*(F.l1_loss(pred[..., 1:, :]-pred[..., :-1, :], target[..., 1:, :]-target[..., :-1, :])
               +F.l1_loss(pred[..., :, 1:]-pred[..., :, :-1], target[..., :, 1:]-target[..., :, :-1]))


def audit_splits(pairs):
    scenes={split:{e.get('scene') for e in pairs[split].values()} for split in ('train','test')}
    if None in scenes['train']|scenes['test']:
        raise ValueError('Every pair must identify its physical scene')
    overlap=scenes['train']&scenes['test']
    targets={split:{str(Path(e['target_image']).resolve()) for e in pairs[split].values()} for split in ('train','test')}
    if overlap or targets['train']&targets['test']:
        raise ValueError(f'Training/validation leakage: shared scenes {sorted(overlap)} or target images')
    return {split:sorted(scenes[split]) for split in scenes}


def build(snapshot: Path, timestep: int):
    sys.path.insert(0, str(DIFIX_SRC))
    from model import Difix
    from safetensors.torch import load_file
    net = Difix(lora_rank_vae=4, timestep=timestep)          # SD-Turbo skeleton + LoRA slots
    vae_sd = load_file(str(snapshot / "vae" / "diffusion_pytorch_model.safetensors"))
    unet_sd = load_file(str(snapshot / "unet" / "diffusion_pytorch_model.safetensors"))
    missing, unexpected = net.vae.load_state_dict(vae_sd, strict=False)
    if unexpected or [k for k in missing if "lora" in k or "skip" in k]:
        raise RuntimeError(f"released VAE does not match the training layout: "
                           f"unexpected {unexpected[:5]}, missing {[k for k in missing if 'lora' in k or 'skip' in k][:5]}")
    net.unet.load_state_dict(unet_sd, strict=True)
    return net, set(vae_sd), set(unet_sd)


@torch.no_grad()
def evaluate(net, pairs: list[dict], size, tokens, lpips_fn, limit: int) -> dict:
    net.set_eval()
    raw_l, out_l, raw_p, out_p = [], [], [], []
    for index, e in enumerate(pairs[:limit]):
        x = load_image(e["image"], size).cuda()[None]
        y = load_image(e["target_image"], size).cuda()[None]
        # Before/after comparisons use the same per-pair latent draw, without
        # advancing the training RNG or choosing a favorable random output.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(20261108+index)
            pred = net(x[:, None], prompt_tokens=tokens)[:, 0]
        raw_l.append(lpips_fn(x, y).item()); out_l.append(lpips_fn(pred, y).item())
        raw_p.append(psnr(x, y)); out_p.append(psnr(pred, y))
    n = max(len(raw_l), 1)
    return {"n": len(raw_l), "lpips_render": sum(raw_l) / n, "lpips_refined": sum(out_l) / n,
            "psnr_render": sum(raw_p) / n, "psnr_refined": sum(out_p) / n}


def export(net, snapshot: Path, vae_keys: set, unet_keys: set, out: Path) -> Path:
    from safetensors.torch import save_file
    dst = out / "diffusers"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(snapshot, dst, symlinks=False)
    vae = {k: v.detach().cpu().contiguous() for k, v in net.vae.state_dict().items() if k in vae_keys}
    unet = {k: v.detach().cpu().contiguous() for k, v in net.unet.state_dict().items() if k in unet_keys}
    assert set(vae) == vae_keys and set(unet) == unet_keys, "export would drop weights"
    for name, sd in (("vae", vae), ("unet", unet)):
        target = dst / name / "diffusion_pytorch_model.safetensors"
        target.unlink()
        save_file(sd, str(target))
    return dst


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pairs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base", default="nvidia/difix")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--height", type=int, default=448)
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--timestep", type=int, default=199)
    p.add_argument("--lambda-lpips", type=float, default=1.0)
    p.add_argument("--lambda-l2", type=float, default=1.0)
    p.add_argument("--lambda-gram", type=float, default=1.0)
    p.add_argument('--lambda-edge', type=float, default=0.)
    p.add_argument('--lambda-semantic',type=float,default=0.)
    p.add_argument('--identity-prob', type=float, default=0.,
                   help='Train-only probability of target-to-itself examples to preserve already-good inputs')
    p.add_argument("--gram-warmup", type=int, default=500)
    p.add_argument("--eval-limit", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if not 0 <= a.identity_prob <= 1 or min(a.lambda_edge,a.lambda_semantic) < 0:
        p.error('identity-prob must be0..1 and extra loss weights nonnegative')
    random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out/'result.json').exists() or (out/'diffusers').exists():
        raise FileExistsError('Preserve previous model; choose a new output directory')
    pairs = json.loads(Path(a.pairs).read_text())
    splits=audit_splits(pairs)
    train, test = list(pairs["train"].values()), list(pairs["test"].values())
    if not train or not test:
        raise SystemExit("need pairs in both train and test splits")
    size = (a.height, a.width)

    import lpips
    import torchvision
    sys.path.insert(0, str(DIFIX_SRC))
    from loss import gram_loss
    snapshot = released_snapshot(a.base)
    net, vae_keys, unet_keys = build(snapshot, a.timestep)
    net.unet.enable_gradient_checkpointing()
    tokens = net.tokenizer("remove degradation", max_length=net.tokenizer.model_max_length,
                           padding="max_length", truncation=True, return_tensors="pt").input_ids.cuda()
    lpips_fn = lpips.LPIPS(net="vgg").cuda().requires_grad_(False)
    vgg = torchvision.models.vgg16(weights="IMAGENET1K_V1").features.cuda().requires_grad_(False)
    vgg_norm = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    semantic=None
    if a.lambda_semantic:
        from .content_loss import SemanticContentLoss
        semantic=SemanticContentLoss()

    from aether.eval.provenance import capture,identity,atomic_json
    log = {"config": vars(a), "train_pairs": len(train), "test_pairs": len(test),
           'scene_splits':splits,'pair_manifest':identity(a.pairs),
           'base_weights':[identity(snapshot/rel) for rel in ('unet/diffusion_pytorch_model.safetensors','vae/diffusion_pytorch_model.safetensors')],
           'provenance':capture(),'evaluation_latents':'fixed per-pair seed20261108+index before and after'}
    log['semantic_teacher']=semantic.provenance if semantic is not None else None
    atomic_json(out/'training_input_audit.json',log)
    log["before"] = evaluate(net, test, size, tokens, lpips_fn, a.eval_limit)
    print("before:", json.dumps(log["before"]), flush=True)

    net.set_train()
    params = list(net.unet.parameters()) + [p_ for n_, p_ in net.vae.named_parameters()
                                             if p_.requires_grad and ("lora" in n_ or "skip" in n_)]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-2)
    t0 = time.time()
    identity_steps=0
    for step in range(1, a.steps + 1):
        batch = random.sample(train, a.batch)
        x = torch.stack([load_image(e["image"], size) for e in batch]).cuda()
        y = torch.stack([load_image(e["target_image"], size) for e in batch]).cuda()
        if a.identity_prob and random.random() < a.identity_prob:
            x=y
            identity_steps+=1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(x[:, None], prompt_tokens=tokens.expand(len(batch), -1))[:, 0]
        loss_l2 = F.mse_loss(pred.float(), y) * a.lambda_l2
        loss_lp = lpips_fn(pred.float(), y).mean() * a.lambda_lpips
        loss = loss_l2 + loss_lp + a.lambda_edge*edge_loss(pred.float(),y)
        loss_semantic=pred.new_zeros(()) if semantic is None else semantic(pred,y)*a.lambda_semantic
        loss=loss+loss_semantic
        if a.lambda_gram > 0 and step > a.gram_warmup:
            c = min(400, a.height, a.width)
            t_, l_ = random.randint(0, a.height - c), random.randint(0, a.width - c)
            crop = lambda im: vgg_norm(im * 0.5 + 0.5)[..., t_:t_ + c, l_:l_ + c]
            loss = loss + gram_loss(crop(pred.float()), crop(y), vgg) * a.lambda_gram
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite refiner loss at step {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 50 == 0 or step == 1:
            print(f"step {step}/{a.steps} loss {loss.item():.4f} (l2 {loss_l2.item():.4f}, lpips {loss_lp.item():.4f}) "
                  f"semantic {loss_semantic.item():.4f}, {(time.time() - t0) / step:.2f}s/step", flush=True)
            atomic_json(out/'train_progress.json',dict(step=step,total=a.steps,identity_steps=identity_steps,
                wall_s=time.time()-t0,loss=float(loss.item()),l2=float(loss_l2.item()),lpips=float(loss_lp.item()),
                semantic=float(loss_semantic.item())))

    log["after"] = evaluate(net, test, size, tokens, lpips_fn, a.eval_limit)
    print("after:", json.dumps(log["after"]), flush=True)
    dst = export(net, snapshot, vae_keys, unet_keys, out)
    log["export"] = str(dst)
    log['identity_steps']=identity_steps
    log['training_wall_s']=time.time()-t0
    (out / "result.json").write_text(json.dumps(log, indent=1))
    print(f"exported {dst}")


if __name__ == "__main__":
    main()

"""
=============================================================================
Step 4 - SpikeGPT-EEG2Text training
-----------------------------------------------------------------------------
Fine-tunes EEG2TextSpikeGPT, which is conditioned through a prefix.
  * bf16 mixed precision (no GradScaler needed)
  * parameter groups: EEG encoder (higher lr) / SpikeGPT backbone (lower lr)
  * warmup + cosine lr schedule, gradient clipping
  * keeps the checkpoint with the lowest dev loss, TensorBoard logging
  * eeg_mode switches between EEG and noise training (four scenarios of Jo et al.)

Usage:
  python -m src.train --config configs/run2_film_only.yaml --eeg-mode eeg
  python -m src.train --config configs/run2_film_only.yaml --eeg-mode noise
=============================================================================
"""
import argparse
import math
import os
import random
import time

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from .data.dataset import load_tokenizer, build_dataloaders
from .models.eeg2text_spikegpt import EEG2TextSpikeGPT


# -----------------------------------------------------------------------------
def set_seed(seed: int):
    """Fix the seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def build_optimizer(model: EEG2TextSpikeGPT, cfg: dict) -> torch.optim.Optimizer:
    """AdamW with one lr per group: LoRA / EEG side (MTE+FiLM) / backbone (head etc.)."""
    tcfg = cfg["train"]
    lora_p, enc_p, bb_p = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name:                       # LoRA adapters (own, higher lr)
            lora_p.append(p)
        elif name.startswith("eeg_encoder") or name.startswith("film"):
            enc_p.append(p)                        # MTE + FiLM (trained from scratch)
        else:
            bb_p.append(p)                         # backbone.head etc. (low lr)

    groups = []
    if enc_p:
        groups.append({"params": enc_p, "lr": float(tcfg["lr_encoder"])})
    if bb_p:
        groups.append({"params": bb_p, "lr": float(tcfg["lr_backbone"])})
    if lora_p:
        groups.append({"params": lora_p, "lr": float(tcfg.get("lr_lora", 3.0e-4))})

    return torch.optim.AdamW(groups, weight_decay=float(tcfg["weight_decay"]))

def make_lr_scheduler(optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup, then cosine decay."""
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        # cosine: decays to 0 after the warmup
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# -----------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device, amp_dtype) -> float:
    """Mean loss on the dev set (with teacher forcing, to monitor training)."""
    model.eval()
    total_loss, n_batch = 0.0, 0
    for batch in loader:
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            out = model(batch["eeg"], batch["eeg_mask"],
                        batch["input_ids"], batch["text_mask"])
        total_loss += out["loss"].item()
        n_batch += 1
    return total_loss / max(1, n_batch)


# -----------------------------------------------------------------------------
def train(cfg: dict, eeg_mode: str):
    tcfg = cfg["train"]
    device = tcfg["device"] if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if tcfg["precision"] == "bf16" else torch.float16

    set_seed(cfg["project"]["seed"])

    # --- data ---
    tokenizer = load_tokenizer(cfg["model"]["spikegpt"]["tokenizer"])
    loaders = build_dataloaders(cfg, tokenizer, eeg_mode=eeg_mode)
    train_loader, dev_loader = loaders["train"], loaders["dev"]
    print(f"[data] train {len(train_loader.dataset)} / dev {len(dev_loader.dataset)}  "
          f"(eeg_mode={eeg_mode})")

    # --- model ---
    sg = cfg["model"]["spikegpt"]
    enc = cfg["model"]["eeg_encoder"]
    model = EEG2TextSpikeGPT(
        spikegpt_ckpt=sg["weights"],
        eeg_dim=cfg["data"]["eeg_dim"],
        ctx_len=sg["ctx_len"],
        mte_layers=enc["n_layer"], mte_heads=enc["n_head"], mte_d_ff=enc["d_ff"],
        prefix_activation=cfg["model"]["eeg_encoder"].get("prefix_activation", "sigmoid")
        if isinstance(cfg["model"]["eeg_encoder"], dict) else "sigmoid",
        use_film=cfg["model"].get("film", False),
        device=device, verbose=True)

    # freezing: freeze_bottom_layers (int) has priority, otherwise freeze_backbone (bool)
    n_freeze = tcfg.get("freeze_bottom_layers", None)
    if n_freeze is not None:
        model.freeze_backbone(n_bottom_layers=int(n_freeze))
    elif tcfg.get("freeze_backbone", False):
        model.freeze_backbone()

    # --- LoRA: adapters on the top blocks, after freezing (more capacity, less overfitting) ---
    lcfg = cfg["model"].get("lora", None)
    if isinstance(lcfg, dict) and lcfg.get("enable", False):
        model.add_lora(n_top_blocks=int(lcfg.get("n_top_blocks", 6)),
                       r=int(lcfg.get("r", 16)), alpha=int(lcfg.get("alpha", 32)),
                       dropout=float(lcfg.get("dropout", 0.0)),
                       targets=tuple(lcfg.get("targets", ["att", "ffn"])))

    pc = model.trainable_param_count()
    print(f"[parameters] trainable {pc['total_trainable']/1e6:.2f}M / all {pc['total']/1e6:.2f}M")

    # --- optimizer / scheduler ---
    optimizer = build_optimizer(model, cfg)
    total_steps = len(train_loader) * tcfg["num_epochs"]
    warmup_steps = int(total_steps * float(tcfg["warmup_ratio"]))
    scheduler = make_lr_scheduler(optimizer, warmup_steps, total_steps)
    print(f"[schedule] {total_steps} steps in total, {warmup_steps} warmup steps")

    # --- logging / checkpoints ---
    run_name = f"{cfg['project']['name']}_train-{eeg_mode}"
    writer = SummaryWriter(os.path.join(cfg["project"]["output_dir"], "tb", run_name))
    ckpt_dir = cfg["project"]["ckpt_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt = os.path.join(ckpt_dir, f"best_train-{eeg_mode}.pt")

    # --- training loop ---
    grad_clip = float(tcfg["grad_clip"])
    log_interval = int(tcfg["log_interval"])
    best_dev = float("inf")
    global_step = 0

    for epoch in range(tcfg["num_epochs"]):
        model.train()
        epoch_loss, t0 = 0.0, time.time()

        for it, batch in enumerate(train_loader):
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(batch["eeg"], batch["eeg_mask"],
                            batch["input_ids"], batch["text_mask"])
            loss = out["loss"]

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            global_step += 1

            if global_step % log_interval == 0:
                lr_now = scheduler.get_last_lr()[0]
                writer.add_scalar("train/loss", loss.item(), global_step)
                writer.add_scalar("train/lr", lr_now, global_step)
                print(f"  epoch {epoch+1} | step {global_step}/{total_steps} "
                      f"| loss {loss.item():.4f} | lr {lr_now:.2e}")

        # --- end of epoch: dev set ---
        dev_loss = evaluate(model, dev_loader, device, amp_dtype)
        train_loss = epoch_loss / max(1, len(train_loader))
        writer.add_scalar("epoch/train_loss", train_loss, epoch + 1)
        writer.add_scalar("epoch/dev_loss", dev_loss, epoch + 1)
        # log the firing rate (for the energy analysis)
        fr = model.get_fire_rates()
        writer.add_scalar("epoch/avg_fire_rate", sum(fr.values()) / len(fr), epoch + 1)

        elapsed = time.time() - t0
        print(f"[Epoch {epoch+1}/{tcfg['num_epochs']}] "
              f"train {train_loss:.4f} | dev {dev_loss:.4f} | {elapsed:.0f}s")

        # --- save the best checkpoint ---
        if dev_loss < best_dev:
            best_dev = dev_loss
            torch.save({
                "model": model.state_dict(),
                "config": cfg,
                "eeg_mode": eeg_mode,
                "epoch": epoch + 1,
                "dev_loss": dev_loss,
            }, best_ckpt)
            print(f"  -> new best (dev {dev_loss:.4f}), saved: {best_ckpt}")

    # --- also save the last epoch (to see whether selection by dev loss favors models that use EEG less) ---
    last_ckpt = os.path.join(ckpt_dir, f"best_train-{eeg_mode}.last.pt")
    torch.save({
        "model": model.state_dict(), "config": cfg, "eeg_mode": eeg_mode,
        "epoch": tcfg["num_epochs"], "dev_loss": dev_loss,
    }, last_ckpt)
    print(f"  -> last epoch saved: {last_ckpt}")

    writer.close()
    print(f"\nTraining finished. best dev loss = {best_dev:.4f}")
    print(f"checkpoint: {best_ckpt}  (+ last: {last_ckpt})")
    return best_ckpt


# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SpikeGPT-EEG2Text training")
    parser.add_argument("--config", default="configs/run2_film_only.yaml")
    parser.add_argument("--eeg-mode", default="eeg", choices=["eeg", "noise"],
                        help="eeg = train on real EEG, noise = train on random numbers (baseline)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    train(cfg, args.eeg_mode)


if __name__ == "__main__":
    main()

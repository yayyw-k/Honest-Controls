"""
=============================================================================
Step 3-C - EEG2Text-SpikeGPT model (prefix conditioning)
-----------------------------------------------------------------------------
Joins the EEG encoder (MTE) and the SpikeGPT backbone by prefix conditioning.

  input sequence = [ EEG prefix embeddings | text token embeddings ]
                 └ EEGEncoder         └ atan(emb(input_ids))  (binary embedding)

  SpikeGPT (RWKV) is causal and recurrent, so the text tokens see the EEG prefix
  through the recurrent state.
  The loss is computed at text positions only (next-token prediction).
=============================================================================
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spikegpt_backbone import SpikeGPTBackbone, load_spikegpt, atan_spike
from .eeg_encoder import EEGEncoder
from .lora import apply_lora_to_backbone

# GPT-NeoX tokenizer: <|endoftext|> = 0 (BOS, EOS and PAD)
PAD_ID = 0
EOS_ID = 0


class FiLM(nn.Module):
    """Feature-wise Linear Modulation: an EEG summary c modulates the text embedding at every step.

    h' = (1 + gamma(c)) * h + beta(c)

    RWKV decays over time and soon forgets the prefix, so with the prefix alone little EEG
    information is left when text is generated. FiLM adds the EEG condition to the input
    embedding of every text step and so avoids this path of forgetting.
    gamma/beta start at 0 -> identity at first (keeps the pretrained prior), then learned.
    """
    def __init__(self, d: int):
        super().__init__()
        self.gamma = nn.Linear(d, d)
        self.beta = nn.Linear(d, d)
        for lin in (self.gamma, self.beta):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, emb: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """emb: (B, L, d) or (B, d).  c: (B, d)."""
        g = self.gamma(c)
        b = self.beta(c)
        if emb.dim() == 3:
            g = g.unsqueeze(1)
            b = b.unsqueeze(1)
        return emb * (1.0 + g) + b


class EEG2TextSpikeGPT(nn.Module):
    """EEG -> text decoder. SpikeGPT 216M backbone + prefix conditioning."""

    def __init__(self,
                 spikegpt_ckpt: str,
                 eeg_dim: int = 840,
                 ctx_len: int = 1024,
                 mte_layers: int = 6,
                 mte_heads: int = 8,
                 mte_d_ff: int = 2048,
                 prefix_activation: str = "sigmoid",
                 binarize_text_emb: bool = True,
                 use_film: bool = False,
                 device: str = "cuda",
                 verbose: bool = True):
        super().__init__()
        # --- SpikeGPT backbone (loads the pretrained 216M weights) ---
        self.backbone: SpikeGPTBackbone = load_spikegpt(
            spikegpt_ckpt, ctx_len=ctx_len, device="cpu", verbose=verbose)
        n_embd = self.backbone.cfg.n_embd
        self.vocab_size = self.backbone.cfg.vocab_size
        self.n_embd = n_embd
        # whether to apply the binary embedding (atan) to the text embedding.
        # True matches pretraining, which used atan(emb(idx)).
        self.binarize_text_emb = binarize_text_emb

        # --- EEG encoder (trained from scratch) ---
        self.eeg_encoder = EEGEncoder(
            eeg_dim=eeg_dim, n_embd=n_embd,
            n_layer=mte_layers, n_head=mte_heads, d_ff=mte_d_ff,
            activation=prefix_activation)

        # --- FiLM conditioning at every step (optional) ---
        self.use_film = use_film
        self.film = FiLM(n_embd) if use_film else None
        if verbose and use_film:
            print("[FiLM] EEG conditioning at every step is on (gamma/beta zero-init)")

        self.to(device)
        self.device = device

    # -------------------------------------------------------------------------
    def _build_text_emb(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Text token ids -> embeddings (optionally binary)."""
        return self.backbone.embed_tokens(input_ids, binarize=self.binarize_text_emb)

    def encode_eeg(self, eeg: torch.Tensor, eeg_mask: torch.Tensor):
        """EEG -> (prefix sequence, FiLM condition vector c).

        prefix : (B, L_eeg, d)  for prefix priming
        c      : (B, d)  masked mean over words (None without FiLM)
        """
        eeg = eeg.to(self.device)
        eeg_mask = eeg_mask.to(self.device)
        prefix = self.eeg_encoder(eeg, eeg_mask)          # (B, L_eeg, d), padding = 0
        c = None
        if self.film is not None:
            denom = eeg_mask.sum(1, keepdim=True).clamp(min=1.0)   # (B,1)
            c = prefix.sum(1) / denom                              # (B, d)
        return prefix, c

    def _apply_film(self, emb: torch.Tensor, c) -> torch.Tensor:
        """Apply the FiLM condition (unchanged if c is None)."""
        return emb if (self.film is None or c is None) else self.film(emb, c)

    # -------------------------------------------------------------------------
    def forward(self, eeg: torch.Tensor, eeg_mask: torch.Tensor,
                input_ids: torch.Tensor, text_mask: torch.Tensor) -> dict:
        """Forward pass for training (teacher forcing).

        Args:
            eeg       : (B, L_eeg, 840)
            eeg_mask  : (B, L_eeg)
            input_ids : (B, L_text) reference tokens
            text_mask : (B, L_text) 1 = token/EOS, 0 = padding
        Returns:
            dict(loss, logits)
        """
        eeg = eeg.to(self.device)
        eeg_mask = eeg_mask.to(self.device)
        input_ids = input_ids.to(self.device)
        text_mask = text_mask.to(self.device)

        B, L_eeg, _ = eeg.shape
        L_text = input_ids.shape[1]

        # --- join prefix and (FiLM-modulated) text embeddings ---
        prefix, c = self.encode_eeg(eeg, eeg_mask)      # (B, L_eeg, d), (B, d)|None
        text_emb = self._build_text_emb(input_ids)      # (B, L_text, d)
        text_emb = self._apply_film(text_emb, c)        # EEG condition at every text step
        full = torch.cat([prefix, text_emb], dim=1)     # (B, L_eeg+L_text, d)

        logits = self.backbone.logits_from_embeds(full)  # (B, L_total, vocab)

        # --- loss at text positions (next-token prediction) ---
        # The logit at position (L_eeg-1 + j) predicts input_ids[:, j],
        # so the last prefix position predicts the first text token.
        pred = logits[:, L_eeg - 1: L_eeg + L_text - 1, :]   # (B, L_text, vocab)

        loss_flat = F.cross_entropy(
            pred.reshape(-1, self.vocab_size),
            input_ids.reshape(-1),
            reduction="none")                                 # (B*L_text,)
        mask_flat = text_mask.reshape(-1).to(loss_flat.dtype)
        loss = (loss_flat * mask_flat).sum() / mask_flat.sum().clamp(min=1.0)

        return {"loss": loss, "logits": logits}

    # -------------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, eeg: torch.Tensor, eeg_mask: torch.Tensor,
                 max_len: int = 56, mode: str = "greedy") -> torch.Tensor:
        """Generation without teacher forcing (incremental RWKV decoding).

        The recurrent state (aa,bb,pp + LIF membrane + token shift) is cached, so every step
        costs O(1) and the whole sequence O(L), instead of O(L^2) for full recomputation.
        For beam search see beam_search_batch in src/eval.py.

        Args:
            eeg, eeg_mask : (B, L_eeg, 840), (B, L_eeg)
            max_len       : maximum number of generated tokens
            mode          : 'greedy'
        Returns:
            (B, <=max_len) generated token ids
        """
        self.eval()
        eeg = eeg.to(self.device)
        eeg_mask = eeg_mask.to(self.device)
        B = eeg.shape[0]

        prefix, c = self.encode_eeg(eeg, eeg_mask)      # (B, L_eeg, d), (B, d)|None
        L_eeg = prefix.shape[1]

        # --- prime the recurrent state with the prefix (L_eeg steps) ---
        states = self.backbone.init_state(B, self.device)
        hidden = None
        for t in range(L_eeg):
            hidden, states = self.backbone.step(prefix[:, t, :], states)

        # --- generate tokens (one step call each) ---
        generated = torch.full((B, 0), PAD_ID, dtype=torch.long, device=self.device)
        finished = torch.zeros(B, dtype=torch.bool, device=self.device)

        for _ in range(max_len):
            logits = self.backbone.head(hidden)          # (B, vocab)
            if mode == "greedy":
                next_id = logits.argmax(dim=-1)          # (B,)
            else:
                raise NotImplementedError("for beam search see src/eval.py")

            next_id = torch.where(finished, torch.full_like(next_id, PAD_ID), next_id)
            generated = torch.cat([generated, next_id.unsqueeze(1)], dim=1)
            finished = finished | (next_id == EOS_ID)
            if finished.all():
                break

            # next step: advance with the embedding of the generated token (+FiLM)
            next_emb = self._build_text_emb(next_id.unsqueeze(1)).squeeze(1)  # (B,d)
            next_emb = self._apply_film(next_emb, c)
            hidden, states = self.backbone.step(next_emb, states)

        return generated

    # -------------------------------------------------------------------------
    def freeze_backbone(self, n_bottom_layers: Optional[int] = None):
        """Freeze the SpikeGPT backbone. With n_bottom_layers only those blocks are frozen;
        with None all of emb/blocks/ln_out (the head stays trainable)."""
        if n_bottom_layers is None:
            for p in self.backbone.emb.parameters():
                p.requires_grad = False
            for p in self.backbone.ln_out.parameters():
                p.requires_grad = False
            for block in self.backbone.blocks:
                for p in block.parameters():
                    p.requires_grad = False
            print("[freeze] whole SpikeGPT backbone frozen (only the head is trained)")
        else:
            for i, block in enumerate(self.backbone.blocks):
                if i < n_bottom_layers:
                    for p in block.parameters():
                        p.requires_grad = False
            print(f"[freeze] bottom {n_bottom_layers} SpikeGPT blocks frozen")

    def add_lora(self, n_top_blocks: int, r: int = 16, alpha: int = 32,
                 dropout: float = 0.0, targets=("att", "ffn"), verbose: bool = True):
        """Attach LoRA adapters to the top blocks (call after freezing).

        Training and evaluation must use the same settings, otherwise the state_dict differs.
        """
        apply_lora_to_backbone(self.backbone, n_top_blocks, r=r, alpha=alpha,
                               dropout=dropout, targets=targets, verbose=verbose)
        self.to(self.device)   # move the new LoRA parameters to the model's device

    def trainable_param_count(self) -> dict:
        """Number of trainable parameters."""
        def count(module):
            return sum(p.numel() for p in module.parameters() if p.requires_grad)
        return {
            "eeg_encoder": count(self.eeg_encoder),
            "backbone": count(self.backbone),
            "total_trainable": count(self),
            "total": sum(p.numel() for p in self.parameters()),
        }

    def get_fire_rates(self) -> dict:
        """LIF firing rates of the last forward (for the energy analysis)."""
        return self.backbone.collect_fire_rates()


# -----------------------------------------------------------------------------
# When run directly: check forward/generate with dummy input
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="EEG2TextSpikeGPT check")
    parser.add_argument("--config", default="configs/run2_film_only.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sg = cfg["model"]["spikegpt"]
    enc = cfg["model"]["eeg_encoder"]

    model = EEG2TextSpikeGPT(
        spikegpt_ckpt=sg["weights"],
        eeg_dim=cfg["data"]["eeg_dim"],
        ctx_len=sg["ctx_len"],
        mte_layers=enc["n_layer"], mte_heads=enc["n_head"], mte_d_ff=enc["d_ff"],
        device=device)

    print("\n[parameters]")
    for k, v in model.trainable_param_count().items():
        print(f"  {k:18s}: {v/1e6:8.2f} M")

    # forward/generate with a dummy batch
    B, L_eeg, L_text = 2, cfg["data"]["max_eeg_len"], cfg["data"]["max_text_len"]
    eeg = torch.randn(B, L_eeg, cfg["data"]["eeg_dim"])
    eeg_mask = torch.ones(B, L_eeg)
    input_ids = torch.randint(0, model.vocab_size, (B, L_text))
    text_mask = torch.ones(B, L_text)

    out = model(eeg, eeg_mask, input_ids, text_mask)
    print(f"\n[forward] loss = {out['loss'].item():.4f}, logits = {tuple(out['logits'].shape)}")

    gen = model.generate(eeg, eeg_mask, max_len=10)
    print(f"[generate] output shape = {tuple(gen.shape)}")
    print(f"[fire rate] mean = {sum(model.get_fire_rates().values())/len(model.get_fire_rates()):.4f}")

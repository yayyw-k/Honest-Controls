"""
=============================================================================
LoRA (Low-Rank Adaptation) for the SpikeGPT backbone
-----------------------------------------------------------------------------
The backbone stays frozen. Low-rank adapters are added only to the linear layers (att/ffn)
of the top blocks, so that it adapts to the EEG (FiLM) signal with few parameters (~0.25M per block).

  W' x = W x + (alpha/r) * B (A x)      A:(r,in), B:(out,r), B starts at 0

Unfreezing the top 6 blocks (134M) overfitted strongly on the small ZuCo data. LoRA adds
capacity but limits overfitting. With B = 0 at the start, the backbone first behaves
exactly as pretrained (delta 0). Not used in configs/run2_film_only.yaml.
=============================================================================
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear(bias=False) and adds a low-rank delta."""

    def __init__(self, orig: nn.Linear, r: int = 16, alpha: int = 32,
                 dropout: float = 0.0):
        super().__init__()
        assert isinstance(orig, nn.Linear)
        self.orig = orig
        for p in self.orig.parameters():
            p.requires_grad = False        # the original weights stay frozen

        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.zeros(r, orig.in_features))
        self.lora_B = nn.Parameter(torch.zeros(orig.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)        # B=0 -> delta 0 at the start (keeps the pretrained model)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.orig(x)
        delta = F.linear(self.drop(x), self.lora_A)   # (..., r)
        delta = F.linear(delta, self.lora_B)          # (..., out)
        return base + self.scaling * delta.to(base.dtype)


# names of the linear layers in att/ffn that LoRA wraps
_TARGET_NAMES = {
    "att": ["key", "value", "receptance", "output"],
    "ffn": ["key", "value", "receptance"],
}


def apply_lora_to_backbone(backbone, n_top_blocks: int, r: int = 16,
                           alpha: int = 32, dropout: float = 0.0,
                           targets=("att", "ffn"), verbose: bool = True) -> int:
    """Replace the att/ffn linear layers of the top n_top_blocks blocks with LoRALinear.

    Returns: number of wrapped layers.
    """
    blocks = backbone.blocks
    n = len(blocks)
    start = max(0, n - n_top_blocks)
    wrapped = 0
    for i in range(start, n):
        blk = blocks[i]
        mods = []
        if "att" in targets and hasattr(blk, "att"):
            mods.append((blk.att, _TARGET_NAMES["att"]))
        if "ffn" in targets and hasattr(blk, "ffn"):
            mods.append((blk.ffn, _TARGET_NAMES["ffn"]))
        for mod, names in mods:
            for nm in names:
                lin = getattr(mod, nm, None)
                if isinstance(lin, nn.Linear):
                    setattr(mod, nm, LoRALinear(lin, r=r, alpha=alpha, dropout=dropout))
                    wrapped += 1
    if verbose:
        print(f"[LoRA] top {n_top_blocks} blocks, {wrapped} linear layers wrapped "
              f"(r={r}, alpha={alpha}, dropout={dropout})")
    return wrapped

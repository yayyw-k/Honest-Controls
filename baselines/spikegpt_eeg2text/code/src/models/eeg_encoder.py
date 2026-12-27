"""
=============================================================================
Step 3-B - EEG encoder (MTE + prefix projection)
-----------------------------------------------------------------------------
As in the EEG-To-Text framework of Wang & Ji, a multi-layer Transformer encoder (MTE)
encodes the sequence of word-level EEG (840-d), which is then projected to the embedding
size of SpikeGPT. The result is the prefix placed before the SpikeGPT input.

Notes:
  * The MTE is an ANN (continuous values), so an energy analysis counts it separately.
  * The activation after the projection (default sigmoid) keeps the prefix close to the
    range of SpikeGPT's binary embedding (0 to 1), to make the input less unusual.
=============================================================================
"""
import torch
import torch.nn as nn


class EEGEncoder(nn.Module):
    """Sequence of word-level EEG (840-d) -> SpikeGPT prefix embeddings.

    Args:
        eeg_dim    : EEG input size (8 bands x 105 = 840)
        n_embd     : SpikeGPT embedding size (216M -> 768)
        n_layer    : number of MTE layers (Wang & Ji: 6)
        n_head     : number of MTE attention heads (8); must divide eeg_dim
        d_ff       : MTE feed-forward size
        activation : activation after the prefix projection ('sigmoid' | 'tanh' | 'none')
        dropout    : MTE dropout
    """
    def __init__(self, eeg_dim: int = 840, n_embd: int = 768,
                 n_layer: int = 6, n_head: int = 8, d_ff: int = 2048,
                 activation: str = "sigmoid", dropout: float = 0.1):
        super().__init__()
        assert eeg_dim % n_head == 0, \
            f"eeg_dim ({eeg_dim}) must be divisible by n_head ({n_head})."

        # --- MTE: Multi-layer Transformer Encoder (works on 840-d) ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=eeg_dim,
            nhead=n_head,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,        # input (B, L, D)
            norm_first=True,         # pre-LN (stable training)
        )
        # enable_nested_tensor=False: avoids a warning when norm_first=True
        self.mte = nn.TransformerEncoder(encoder_layer, num_layers=n_layer,
                                         enable_nested_tensor=False)

        # --- prefix projection: 840 -> n_embd ---
        self.proj = nn.Linear(eeg_dim, n_embd)

        # --- activation ---
        if activation == "sigmoid":
            self.act = nn.Sigmoid()
        elif activation == "tanh":
            self.act = nn.Tanh()
        elif activation == "none":
            self.act = nn.Identity()
        else:
            raise ValueError(f"unknown activation: {activation}")

    def forward(self, eeg: torch.Tensor, eeg_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            eeg      : (B, L_eeg, 840) word-level EEG features
            eeg_mask : (B, L_eeg) 1 = word, 0 = padding
        Returns:
            prefix   : (B, L_eeg, n_embd) SpikeGPT prefix embeddings
        """
        # src_key_padding_mask of nn.TransformerEncoder: True = ignore (padding)
        pad_mask = (eeg_mask == 0)            # (B, L_eeg) bool

        h = self.mte(eeg, src_key_padding_mask=pad_mask)   # (B, L_eeg, 840)
        h = self.proj(h)                                    # (B, L_eeg, n_embd)
        h = self.act(h)

        # set padded positions to 0 (removes meaningless values from the prefix)
        h = h * eeg_mask.unsqueeze(-1).to(h.dtype)
        return h

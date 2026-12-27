# Portions adapted from SpikeGPT (github.com/ridgerchu/SpikeGPT, src/model.py), Copyright (c) 2023, Ruijie Zhu, BSD 2-Clause,
# which builds on RWKV-LM (github.com/BlinkDL/RWKV-LM), Apache License 2.0. Changed: rewritten without CUDA kernels, with
# single-step decoding. Full texts: THIRD_PARTY_NOTICES.md and licenses/Apache-2.0.txt.
"""
=============================================================================
Step 3-A - SpikeGPT backbone (reimplemented in plain PyTorch)
-----------------------------------------------------------------------------
Reimplements the GPT (RWKV-based SNN) of ridgerchu/SpikeGPT in plain PyTorch.
  * Module and parameter names are identical to the original, so that the pretrained
    216M weights load with load_state_dict.
  * The RWKV WKV operation is a plain PyTorch recursion instead of a custom CUDA kernel,
    so nothing has to be compiled and the spike tensors are accessible.
  * forward_embeds() takes embeddings instead of token ids (for prefix conditioning).

Counterparts in the original:
  GPT.emb / GPT.blocks / GPT.ln_out / GPT.head
  Block.ln0/ln1/ln2 / Block.att(RWKV_TimeMix) / Block.ffn(RWKV_ChannelMix)
=============================================================================
"""
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# 1) Heaviside with ATan surrogate (makes spikes, with a differentiable backward)
# -----------------------------------------------------------------------------
class _ATanHeaviside(torch.autograd.Function):
    """Heaviside step. forward gives 0/1 spikes, backward an arctan surrogate gradient.

    Same behavior as spikingjelly's surrogate.ATan(alpha=2.0), which the original SpikeGPT uses.
    """
    @staticmethod
    def forward(ctx, x, alpha: float = 2.0):
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        alpha = ctx.alpha
        # derivative of the arctan surrogate: alpha/2 / (1 + (pi/2 * alpha * x)^2)
        sg = alpha / 2.0 / (1.0 + (math.pi / 2.0 * alpha * x) ** 2)
        return grad_output * sg, None


def atan_spike(x: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    """Continuous value -> {0,1} spike (surrogate gradient)."""
    return _ATanHeaviside.apply(x, alpha)


# -----------------------------------------------------------------------------
# 2) Multi-step LIF neuron (replaces spikingjelly's MultiStepLIFNode)
# -----------------------------------------------------------------------------
class MultiStepLIF(nn.Module):
    """Leaky integrate-and-fire neuron (several time steps, no trainable parameters).

    Original: neuron.MultiStepLIFNode(tau=2., v_threshold=1., surrogate=ATan(2.0))
      - decay_input=True, v_reset=0 (hard reset)
      - membrane: H[t] = V[t-1] + (X[t] - V[t-1]) / tau
      - spike:    S[t] = Heaviside(H[t] - v_threshold)
      - reset:    V[t] = H[t] * (1 - S[t])
    Input/output shape: (T, B, C), time first.
    """
    def __init__(self, tau: float = 2.0, v_threshold: float = 1.0, alpha: float = 2.0):
        super().__init__()
        self.tau = tau
        self.v_threshold = v_threshold
        self.alpha = alpha
        self.last_fire_rate: float = 0.0  # for the energy analysis (firing rate of the last forward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[0]
        v = torch.zeros_like(x[0])
        spikes = []
        for t in range(T):
            h = v + (x[t] - v) / self.tau
            s = atan_spike(h - self.v_threshold, self.alpha)
            v = h * (1.0 - s)
            spikes.append(s)
        out = torch.stack(spikes, dim=0)
        # record the firing rate (share of non-zero spikes)
        self.last_fire_rate = out.detach().float().mean().item()
        return out

    def step(self, x_t: torch.Tensor, v: torch.Tensor):
        """One time step (for incremental decoding).

        Args:  x_t (B,C) input, v (B,C) previous membrane potential
        Returns: (spikes (B,C), new membrane potential (B,C))
        """
        h = v + (x_t - v) / self.tau
        s = atan_spike(h - self.v_threshold, self.alpha)
        return s, h * (1.0 - s)


# -----------------------------------------------------------------------------
# 3) RWKV WKV operation (linear attention, plain PyTorch recursion instead of the CUDA kernel)
# -----------------------------------------------------------------------------
def rwkv_wkv(time_decay: torch.Tensor, time_first: torch.Tensor,
             k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """WKV (time mixing) operation of RWKV, numerically stable version.

    Same as WKV.forward of the original CUDA kernel: w = -exp(time_decay) inside.
    Args:
        time_decay : (C,)  trainable parameter (raw; -exp is applied inside)
        time_first : (C,)  weight of the current step (u)
        k, v       : (B, T, C)
    Returns:
        (B, T, C)
    """
    B, T, C = k.shape
    dtype = k.dtype
    # WKV is computed in fp32 (bf16/fp16 are numerically unstable here)
    w = -torch.exp(time_decay.float())          # (C,)  negative log decay
    u = time_first.float()                       # (C,)
    k = k.float()
    v = v.float()

    y = torch.empty(B, T, C, device=k.device, dtype=torch.float32)
    aa = torch.zeros(B, C, device=k.device)      # numerator state
    bb = torch.zeros(B, C, device=k.device)      # denominator state
    pp = torch.full((B, C), -1e38, device=k.device)  # maximum in log scale (for stability)

    for t in range(T):
        kt = k[:, t]
        vt = v[:, t]
        # --- output of the current step (with the bonus u) ---
        ww = u + kt
        p = torch.maximum(pp, ww)
        e1 = torch.exp(pp - p)
        e2 = torch.exp(ww - p)
        y[:, t] = (e1 * aa + e2 * vt) / (e1 * bb + e2)
        # --- update the state (with the decay w) ---
        ww = pp + w
        p = torch.maximum(ww, kt)
        e1 = torch.exp(ww - p)
        e2 = torch.exp(kt - p)
        aa = e1 * aa + e2 * vt
        bb = e1 * bb + e2
        pp = p

    return y.to(dtype)


def _time_shift(x: torch.Tensor) -> torch.Tensor:
    """Token shift: every position sees the previous one (0 at the start).

    Same as nn.ZeroPad2d((0,0,1,-1)) in the original.
    """
    return F.pad(x, (0, 0, 1, -1))


# -----------------------------------------------------------------------------
# 4) RWKV TimeMix (token mixer, same keys as RWKV_TimeMix in the original)
# -----------------------------------------------------------------------------
class RWKV_TimeMix(nn.Module):
    def __init__(self, n_embd: int):
        super().__init__()
        attn_sz = n_embd
        # trainable parameters (values are overwritten by the pretrained weights)
        self.time_decay = nn.Parameter(torch.zeros(attn_sz))
        self.time_first = nn.Parameter(torch.zeros(attn_sz))
        self.time_mix_k = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.time_mix_v = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.time_mix_r = nn.Parameter(torch.zeros(1, 1, n_embd))

        self.key = nn.Linear(n_embd, attn_sz, bias=False)
        self.value = nn.Linear(n_embd, attn_sz, bias=False)
        self.receptance = nn.Linear(n_embd, attn_sz, bias=False)
        self.output = nn.Linear(attn_sz, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C). Mix with the previous token to form k/v/r
        xx = _time_shift(x)
        xk = x * self.time_mix_k + xx * (1 - self.time_mix_k)
        xv = x * self.time_mix_v + xx * (1 - self.time_mix_v)
        xr = x * self.time_mix_r + xx * (1 - self.time_mix_r)

        k = self.key(xk)
        v = self.value(xv)
        r = self.receptance(xr)
        sr = torch.sigmoid(r)  # receptance = 'forget gate'

        rwkv = sr * rwkv_wkv(self.time_decay, self.time_first, k, v)
        return self.output(rwkv)

    def forward_step(self, x_t: torch.Tensor, state: tuple):
        """One time step (for incremental decoding).

        Args:
            x_t   : (B, C) current input
            state : (tm_prev (B,C), aa (B,C), bb (B,C), pp (B,C))
                    tm_prev = previous input (for the token shift), aa/bb/pp = recurrent WKV state
        Returns:
            (out (B,C), new state)
        """
        tm_prev, aa, bb, pp = state
        mk = self.time_mix_k.squeeze(0)   # (1,C)
        mv = self.time_mix_v.squeeze(0)
        mr = self.time_mix_r.squeeze(0)
        xk = x_t * mk + tm_prev * (1 - mk)
        xv = x_t * mv + tm_prev * (1 - mv)
        xr = x_t * mr + tm_prev * (1 - mr)

        k = self.key(xk)
        v = self.value(xv)
        sr = torch.sigmoid(self.receptance(xr))

        # --- one WKV step (fp32, same as one iteration of rwkv_wkv) ---
        w = -torch.exp(self.time_decay.float())   # (C,)
        u = self.time_first.float()                # (C,)
        kf = k.float()
        vf = v.float()
        ww = u + kf
        p = torch.maximum(pp, ww)
        e1 = torch.exp(pp - p)
        e2 = torch.exp(ww - p)
        wkv = (e1 * aa + e2 * vf) / (e1 * bb + e2)
        # update the state
        ww2 = pp + w
        p2 = torch.maximum(ww2, kf)
        e1b = torch.exp(ww2 - p2)
        e2b = torch.exp(kf - p2)
        aa2 = e1b * aa + e2b * vf
        bb2 = e1b * bb + e2b

        out = self.output(sr * wkv.to(x_t.dtype))
        return out, (x_t, aa2, bb2, p2)


# -----------------------------------------------------------------------------
# 5) RWKV ChannelMix (channel mixer = SRFFN, same keys as RWKV_ChannelMix in the original)
# -----------------------------------------------------------------------------
class RWKV_ChannelMix(nn.Module):
    def __init__(self, n_embd: int):
        super().__init__()
        self.time_mix_k = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.time_mix_r = nn.Parameter(torch.zeros(1, 1, n_embd))

        hidden_sz = 4 * n_embd  # 4d, the usual size for GEGLU
        self.key = nn.Linear(n_embd, hidden_sz, bias=False)
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(hidden_sz, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xx = _time_shift(x)
        xk = x * self.time_mix_k + xx * (1 - self.time_mix_k)
        xr = x * self.time_mix_r + xx * (1 - self.time_mix_r)

        k = self.key(xk)
        k = torch.square(torch.relu(k))   # ReLU^2 activation (gives dynamic sparsity)
        kv = self.value(k)
        return torch.sigmoid(self.receptance(xr)) * kv

    def forward_step(self, x_t: torch.Tensor, cm_prev: torch.Tensor):
        """One time step (for incremental decoding).

        Args:  x_t (B,C), cm_prev (B,C) previous input (for the token shift)
        Returns: (out (B,C), new cm_prev = x_t)
        """
        mk = self.time_mix_k.squeeze(0)
        mr = self.time_mix_r.squeeze(0)
        xk = x_t * mk + cm_prev * (1 - mk)
        xr = x_t * mr + cm_prev * (1 - mr)

        k = torch.square(torch.relu(self.key(xk)))
        kv = self.value(k)
        out = torch.sigmoid(self.receptance(xr)) * kv
        return out, x_t


# -----------------------------------------------------------------------------
# 6) Block (same keys as Block in the original)
# -----------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, n_embd: int, layer_id: int, use_ffn_pre: bool = False):
        super().__init__()
        self.layer_id = layer_id
        self.use_ffn_pre = use_ffn_pre

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        if layer_id == 0:
            self.ln0 = nn.LayerNorm(n_embd)

        # LIF neurons (no trainable parameters, so not in the state_dict)
        self.lif1 = MultiStepLIF(tau=2.0, v_threshold=1.0, alpha=2.0)
        self.lif2 = MultiStepLIF(tau=2.0, v_threshold=1.0, alpha=2.0)
        self.dropout = nn.Dropout(0.03)

        # supports the variant whose layer 0 is ffnPre (most SpikeGPT models use att)
        if layer_id == 0 and use_ffn_pre:
            self.ffnPre = RWKV_ChannelMix(n_embd)
        else:
            self.att = RWKV_TimeMix(n_embd)
        self.ffn = RWKV_ChannelMix(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.layer_id == 0:
            x = self.ln0(x)

        # --- token mixer path (SEW-ResNet residual) ---
        if self.layer_id == 0 and self.use_ffn_pre:
            mix = self.ffnPre(self.ln1(x))
        else:
            mix = self.att(self.ln1(x))
        # LIF takes (T,B,C), so permute
        x = x + self.lif1(mix.permute(1, 0, 2)).permute(1, 0, 2)

        # --- channel mixer path ---
        ffn = self.ffn(self.ln2(x))
        x = x + self.lif2(ffn.permute(1, 0, 2)).permute(1, 0, 2)

        return self.dropout(x)

    # --- for incremental decoding ---
    def init_state(self, B: int, device, dtype) -> dict:
        """Initialize the recurrent state of one block."""
        C = self.ln1.normalized_shape[0]
        zero = lambda dt: torch.zeros(B, C, device=device, dtype=dt)
        return {
            "tm_prev": zero(dtype),                              # TimeMix token-shift
            "aa": zero(torch.float32),                           # WKV numerator
            "bb": zero(torch.float32),                           # WKV denominator
            "pp": torch.full((B, C), -1e38, device=device),      # WKV stabilizing maximum
            "cm_prev": zero(dtype),                              # ChannelMix token-shift
            "lif1_v": zero(dtype),                               # membrane potential of LIF1
            "lif2_v": zero(dtype),                               # membrane potential of LIF2
        }

    def forward_step(self, x_t: torch.Tensor, st: dict):
        """One time step of one block. Returns: (x_t (B,C), new state)."""
        if self.layer_id == 0 and self.use_ffn_pre:
            raise NotImplementedError("the use_ffn_pre variant has no incremental step")
        if self.layer_id == 0:
            x_t = self.ln0(x_t)

        # --- TimeMix path ---
        tm_in = self.ln1(x_t)
        mix, tm_state = self.att.forward_step(
            tm_in, (st["tm_prev"], st["aa"], st["bb"], st["pp"]))
        s1, lif1_v = self.lif1.step(mix, st["lif1_v"])
        x_t = x_t + s1

        # --- ChannelMix path ---
        cm_in = self.ln2(x_t)
        ffn_out, cm_prev = self.ffn.forward_step(cm_in, st["cm_prev"])
        s2, lif2_v = self.lif2.step(ffn_out, st["lif2_v"])
        x_t = x_t + s2

        new_st = {
            "tm_prev": tm_state[0], "aa": tm_state[1],
            "bb": tm_state[2], "pp": tm_state[3],
            "cm_prev": cm_prev, "lif1_v": lif1_v, "lif2_v": lif2_v,
        }
        return x_t, new_st


# -----------------------------------------------------------------------------
# 7) SpikeGPT backbone
# -----------------------------------------------------------------------------
@dataclass
class SpikeGPTConfig:
    vocab_size: int
    n_layer: int
    n_embd: int
    ctx_len: int = 1024
    use_ffn_pre: bool = False


class SpikeGPTBackbone(nn.Module):
    """SpikeGPT. Accepts embeddings directly, for prefix conditioning."""

    def __init__(self, cfg: SpikeGPTConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([
            Block(cfg.n_embd, i, use_ffn_pre=cfg.use_ffn_pre)
            for i in range(cfg.n_layer)
        ])
        self.ln_out = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

    # --- for prefix conditioning: takes embeddings, returns hidden states ---
    def forward_embeds(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Args: inputs_embeds (B, T, n_embd). Returns: hidden (B, T, n_embd)."""
        assert inputs_embeds.shape[1] <= self.cfg.ctx_len, \
            f"sequence length {inputs_embeds.shape[1]} > ctx_len {self.cfg.ctx_len}"
        x = inputs_embeds
        for block in self.blocks:
            x = block(x)
        return self.ln_out(x)

    def logits_from_embeds(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Embeddings -> vocabulary logits."""
        return self.head(self.forward_embeds(inputs_embeds))

    # --- for incremental decoding ---
    def init_state(self, B: int, device) -> list:
        """Initialize the recurrent state of all blocks (list of one dict per block)."""
        dtype = self.emb.weight.dtype
        return [blk.init_state(B, device, dtype) for blk in self.blocks]

    def step(self, x_t: torch.Tensor, states: list):
        """Pass one embedding (B,C) through all blocks and ln_out.

        Returns: (hidden (B,C), new states)
        """
        new_states = []
        for blk, st in zip(self.blocks, states):
            x_t, st = blk.forward_step(x_t, st)
            new_states.append(st)
        return self.ln_out(x_t), new_states

    def embed_tokens(self, idx: torch.Tensor, binarize: bool = True) -> torch.Tensor:
        """Token ids -> embeddings. binarize=True applies the binary embedding (atan) of the original."""
        e = self.emb(idx)
        return atan_spike(e) if binarize else e

    def collect_fire_rates(self) -> dict:
        """Last firing rate of every LIF neuron (for the energy analysis)."""
        rates = {}
        for i, block in enumerate(self.blocks):
            rates[f"block{i}.lif1"] = block.lif1.last_fire_rate
            rates[f"block{i}.lif2"] = block.lif2.last_fire_rate
        return rates


def index_states(states: list, idx: torch.Tensor) -> list:
    """For beam search: reorder the recurrent state by parent beam (gather).

    Args:  states (list of one dict per block), idx (chosen beams (n,))
    Returns: new states, index_select on dim 0
    """
    return [{k: v.index_select(0, idx) for k, v in st.items()} for st in states]


# -----------------------------------------------------------------------------
# 8) Loading the pretrained 216M weights
# -----------------------------------------------------------------------------
def load_spikegpt(ckpt_path: str, ctx_len: int = 1024,
                   device: str = "cpu", verbose: bool = True) -> SpikeGPTBackbone:
    """Load a pretrained SpikeGPT checkpoint (.pth).

    vocab_size / n_layer / n_embd / ffnPre are read from the state_dict keys,
    so variants other than 216M load as well.
    """
    state = torch.load(ckpt_path, map_location="cpu")
    # some checkpoints have the form {'model': state_dict}
    if isinstance(state, dict) and "model" in state and "emb.weight" not in state:
        state = state["model"]

    # --- detect the architecture ---
    vocab_size, n_embd = state["emb.weight"].shape
    layer_ids = set()
    for k in state.keys():
        if k.startswith("blocks."):
            layer_ids.add(int(k.split(".")[1]))
    n_layer = max(layer_ids) + 1
    use_ffn_pre = "blocks.0.ffnPre.key.weight" in state

    cfg = SpikeGPTConfig(vocab_size=vocab_size, n_layer=n_layer,
                         n_embd=n_embd, ctx_len=ctx_len, use_ffn_pre=use_ffn_pre)
    if verbose:
        print(f"[SpikeGPT] detected: vocab={vocab_size}, n_layer={n_layer}, "
              f"n_embd={n_embd}, use_ffn_pre={use_ffn_pre}")

    model = SpikeGPTBackbone(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if verbose:
        # LIF/dropout have no parameters, so they are never missing. Warn only about real gaps.
        real_missing = [m for m in missing if not m.endswith(".last_fire_rate")]
        if real_missing:
            print(f"[SpikeGPT][warning] {len(real_missing)} missing parameters: {real_missing[:5]} ...")
        if unexpected:
            print(f"[SpikeGPT][warning] {len(unexpected)} unexpected keys: {unexpected[:5]} ...")
        if not real_missing and not unexpected:
            print("[SpikeGPT] pretrained weights loaded (all keys match)")

    return model.to(device)

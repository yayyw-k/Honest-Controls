"""
=============================================================================
Step 5 - SpikeGPT-EEG2Text evaluation
-----------------------------------------------------------------------------
Follows the recommendations of Jo et al. (2024), "Are EEG-to-Text Models Working?":

  (1) teacher forcing both ON and OFF
        - ON : the reference tokens are given as input, then argmax (this inflated earlier results)
        - OFF: the model generates on its own (what it can really do), with beam search
  (2) comparison with a noise baseline
        - one checkpoint is evaluated on both the EEG and the random test set
        - similar scores for EEG and noise mean that the model did not learn from EEG

Metrics: BLEU-1 to 4, ROUGE-1 (P/R/F), WER

Usage:
  python -m src.eval --ckpt checkpoints/best_train-eeg.pt
=============================================================================
"""
import argparse
import os
from typing import List

import torch
import yaml
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import jiwer

from .data.dataset import load_tokenizer, build_dataloaders
from .models.eeg2text_spikegpt import EEG2TextSpikeGPT, PAD_ID, EOS_ID
from .models.spikegpt_backbone import index_states


# -----------------------------------------------------------------------------
# Decoding helpers
# -----------------------------------------------------------------------------
def ids_to_text(ids: List[int], tokenizer) -> str:
    """Token ids -> string. Cuts at the first EOS and removes PAD."""
    cut = []
    for i in ids:
        if i == EOS_ID and len(cut) > 0:   # stop at the first EOS
            break
        cut.append(i)
    return tokenizer.decode(cut).strip()


# -----------------------------------------------------------------------------
# (1) Teacher forcing: reference tokens as input, then argmax (the inflated setting)
# -----------------------------------------------------------------------------
@torch.no_grad()
def decode_teacher_forcing(model, batch, tokenizer) -> List[str]:
    out = model(batch["eeg"], batch["eeg_mask"],
                batch["input_ids"], batch["text_mask"])
    logits = out["logits"]                       # (B, L_total, vocab)
    L_eeg = batch["eeg"].shape[1]
    L_text = batch["input_ids"].shape[1]
    # Span of the text predictions (aligned as in the loss of forward)
    pred = logits[:, L_eeg - 1: L_eeg + L_text - 1, :]   # (B, L_text, vocab)
    pred_ids = pred.argmax(dim=-1)                        # (B, L_text)
    return [ids_to_text(row.tolist(), tokenizer) for row in pred_ids]


# -----------------------------------------------------------------------------
# (2) Without teacher forcing: free generation with beam search
# -----------------------------------------------------------------------------
@torch.no_grad()
def beam_search_batch(model, eeg, eeg_mask, tokenizer,
                      beam_size=5, max_len=56,
                      repetition_penalty=5.0, no_repeat_ngram=2) -> List[str]:
    """Beam search for every sample of a batch (incremental RWKV decoding).

    The beam_size hypotheses of a sample share the batch dimension and the recurrent RWKV state is cached,
    so each step needs one backbone.step call (O(L) instead of O(L^2) for full recomputation).
    When parent beams are chosen, index_states reorders the recurrent state.
    """
    device = model.device
    eeg = eeg.to(device)
    eeg_mask = eeg_mask.to(device)
    prefix_all, c_all = model.encode_eeg(eeg, eeg_mask)  # (B, L_eeg, d), (B, d)|None
    B, L_eeg, _ = prefix_all.shape
    vocab = model.vocab_size
    results = []

    for b in range(B):
        prefix = prefix_all[b:b + 1]                     # (1, L_eeg, d)
        c_b = c_all[b:b + 1] if c_all is not None else None   # (1, d)|None

        # --- prime the recurrent state with the prefix (B=1) ---
        states = model.backbone.init_state(1, device)
        hidden = None
        for t in range(L_eeg):
            hidden, states = model.backbone.step(prefix[:, t, :], states)

        # --- copy to beam_size beams (only beam 0 is active in the first step, to avoid duplicates) ---
        rep = torch.zeros(beam_size, dtype=torch.long, device=device)
        states = index_states(states, rep)
        hidden = hidden.index_select(0, rep)             # (beam, d)
        beam_toks = [[] for _ in range(beam_size)]
        beam_scores = torch.full((beam_size,), -1e9, device=device)
        beam_scores[0] = 0.0
        finished = []                                     # (toks, score)

        for _ in range(max_len):
            logits = model.backbone.head(hidden).float()  # (n_beam, vocab)
            n_beam = logits.shape[0]

            # repetition penalty / no-repeat 2-gram (per beam)
            for bi in range(n_beam):
                lg = logits[bi]
                toks = beam_toks[bi]
                for t in set(toks):
                    lg[t] = lg[t] / repetition_penalty if lg[t] > 0 else lg[t] * repetition_penalty
                if no_repeat_ngram == 2 and len(toks) >= 1:
                    prev = toks[-1]
                    for i in range(len(toks) - 1):
                        if toks[i] == prev:
                            lg[toks[i + 1]] = -float("inf")

            logp = torch.log_softmax(logits, dim=-1)              # (n_beam, vocab)
            total = beam_scores[:n_beam, None] + logp             # cumulative score
            topv, topi = total.reshape(-1).topk(beam_size)
            parents = (topi // vocab).tolist()
            tokens = (topi % vocab).tolist()
            scores = topv.tolist()

            new_toks, new_scores, sel_parents, sel_tokens = [], [], [], []
            for v, p, tk in zip(scores, parents, tokens):
                if tk == EOS_ID:
                    finished.append((beam_toks[p] + [tk], v))
                else:
                    new_toks.append(beam_toks[p] + [tk])
                    new_scores.append(v)
                    sel_parents.append(p)
                    sel_tokens.append(tk)
            if not new_toks:
                break

            beam_toks = new_toks
            beam_scores = torch.tensor(new_scores, device=device)
            # gather the recurrent states of the parent beams and advance one step
            pidx = torch.tensor(sel_parents, dtype=torch.long, device=device)
            states = index_states(states, pidx)
            tok_emb = model._build_text_emb(
                torch.tensor(sel_tokens, device=device).unsqueeze(1)).squeeze(1)  # (n,d)
            tok_emb = model._apply_film(tok_emb, c_b)    # c_b (1,d) is broadcast over n_beam
            hidden, states = model.backbone.step(tok_emb, states)

        pool = finished if finished else [
            (beam_toks[i], beam_scores[i].item()) for i in range(len(beam_toks))]
        best = max(pool, key=lambda x: x[1])[0]
        results.append(ids_to_text(best, tokenizer))

    return results


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------
def compute_metrics(preds: List[str], refs: List[str]) -> dict:
    """BLEU-1 to 4, ROUGE-1 (P/R/F) and WER."""
    smooth = SmoothingFunction().method1
    # BLEU: whitespace tokens, lower case
    pred_tok = [p.lower().split() for p in preds]
    ref_tok = [[r.lower().split()] for r in refs]   # corpus_bleu: list of lists of references

    bleu = {}
    for n in range(1, 5):
        weights = tuple([1.0 / n] * n + [0.0] * (4 - n))
        bleu[f"BLEU-{n}"] = corpus_bleu(ref_tok, pred_tok,
                                        weights=weights, smoothing_function=smooth) * 100

    # ROUGE-1
    scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
    p_sum = r_sum = f_sum = 0.0
    for pred, ref in zip(preds, refs):
        s = scorer.score(ref, pred)["rouge1"]
        p_sum += s.precision
        r_sum += s.recall
        f_sum += s.fmeasure
    n = max(1, len(preds))
    rouge = {"ROUGE1-P": p_sum / n * 100,
             "ROUGE1-R": r_sum / n * 100,
             "ROUGE1-F": f_sum / n * 100}

    # WER (an empty prediction gets a placeholder, because jiwer raises an error otherwise)
    safe_preds = [p if p.strip() else "<empty>" for p in preds]
    wer = jiwer.wer(refs, safe_preds) * 100

    return {**bleu, **rouge, "WER": wer}


# -----------------------------------------------------------------------------
# Evaluate one scenario
# -----------------------------------------------------------------------------
@torch.no_grad()
def run_scenario(model, test_loader, tokenizer, teacher_forcing: bool,
                 beam_size: int, max_len: int, rep_pen: float, no_repeat: int):
    model.eval()
    preds, refs = [], []
    for batch in test_loader:
        refs.extend(batch["text"])
        if teacher_forcing:
            preds.extend(decode_teacher_forcing(model, batch, tokenizer))
        else:
            preds.extend(beam_search_batch(
                model, batch["eeg"], batch["eeg_mask"], tokenizer,
                beam_size=beam_size, max_len=max_len,
                repetition_penalty=rep_pen, no_repeat_ngram=no_repeat))
    metrics = compute_metrics(preds, refs)
    return metrics, preds, refs


# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SpikeGPT-EEG2Text evaluation")
    parser.add_argument("--ckpt", required=True, help="trained checkpoint (.pt)")
    parser.add_argument("--config", default="configs/run2_film_only.yaml")
    parser.add_argument("--n-examples", type=int, default=10,
                        help="number of decoded examples to print")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    ecfg = cfg["eval"]
    device = cfg["train"]["device"] if torch.cuda.is_available() else "cpu"

    # --- load the model ---
    ckpt = torch.load(args.ckpt, map_location="cpu")
    sg = cfg["model"]["spikegpt"]
    enc = cfg["model"]["eeg_encoder"]
    model = EEG2TextSpikeGPT(
        spikegpt_ckpt=sg["weights"], eeg_dim=cfg["data"]["eeg_dim"],
        ctx_len=sg["ctx_len"],
        mte_layers=enc["n_layer"], mte_heads=enc["n_head"], mte_d_ff=enc["d_ff"],
        use_film=cfg["model"].get("film", False),
        device=device, verbose=False)
    # attach LoRA as in training, otherwise the state_dict does not match
    lcfg = cfg["model"].get("lora", None)
    if isinstance(lcfg, dict) and lcfg.get("enable", False):
        model.add_lora(n_top_blocks=int(lcfg.get("n_top_blocks", 6)),
                       r=int(lcfg.get("r", 16)), alpha=int(lcfg.get("alpha", 32)),
                       dropout=float(lcfg.get("dropout", 0.0)),
                       targets=tuple(lcfg.get("targets", ["att", "ffn"])), verbose=False)
    model.load_state_dict(ckpt["model"])
    train_mode = ckpt.get("eeg_mode", "?")
    print(f"[load] {args.ckpt}  (train_mode={train_mode}, epoch={ckpt.get('epoch','?')})")

    tokenizer = load_tokenizer(sg["tokenizer"])

    # --- the 4 scenarios (eval_mode x TF) ---
    results = {}
    examples_to_show = None
    for eval_mode in ["eeg", "noise"]:
        test_loader = build_dataloaders(cfg, tokenizer, eeg_mode=eval_mode)["test"]
        for tf in ecfg["teacher_forcing"]:          # [True, False]
            tag = f"eval-{eval_mode} | TF={'ON' if tf else 'OFF'}"
            print(f"\n[eval] {tag} ...")
            metrics, preds, refs = run_scenario(
                model, test_loader, tokenizer, teacher_forcing=tf,
                beam_size=ecfg["beam_size"], max_len=cfg["data"]["max_text_len"],
                rep_pen=ecfg["repetition_penalty"],
                no_repeat=ecfg["no_repeat_ngram_size"])
            results[tag] = metrics
            print("  " + "  ".join(f"{k} {v:.2f}" for k, v in metrics.items()))
            # keep the examples of EEG + TF OFF (the most informative case)
            if eval_mode == "eeg" and not tf:
                examples_to_show = list(zip(refs, preds))

    # --- save the result table ---
    os.makedirs(cfg["project"]["output_dir"], exist_ok=True)
    base = os.path.splitext(os.path.basename(args.ckpt))[0]
    out_path = os.path.join(cfg["project"]["output_dir"], f"eval_{base}.txt")
    with open(out_path, "w") as f:
        f.write(f"checkpoint: {args.ckpt}  (train_mode={train_mode})\n")
        f.write("=" * 90 + "\n")
        header = ["scenario"] + list(next(iter(results.values())).keys())
        f.write("  ".join(f"{h:>10s}" for h in header) + "\n")
        for tag, m in results.items():
            row = [f"{tag:>10s}"] + [f"{v:10.2f}" for v in m.values()]
            f.write("  ".join(row) + "\n")
        f.write("\n[decoded examples - eval-eeg, TF OFF]\n")
        if examples_to_show:
            for ref, pred in examples_to_show[:args.n_examples]:
                f.write(f"  GT  : {ref}\n  PRED: {pred}\n  {'-'*60}\n")

    print(f"\n[saved] {out_path}")
    print("\n" + "=" * 70)
    print(" What to check (Jo et al.):")
    print("  * a large BLEU-1 gap between TF ON and OFF -> TF inflated the score")
    print("  * similar scores for eval-eeg and eval-noise -> the model did not learn from EEG")
    print("=" * 70)


if __name__ == "__main__":
    main()

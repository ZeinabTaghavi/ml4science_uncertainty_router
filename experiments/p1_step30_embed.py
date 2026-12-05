"""Round 7 (secondary, text), R7 Step 1: frozen text embeddings of every row, cached to outputs/p1/emb/.

CUDA_VISIBLE_DEVICES=0 python experiments/p1_step30_embed.py   (about 1 min on one GPU; ~10 min on CPU)
  -> outputs/p1/emb/<encoder>_<field>_<pooling>.npy   (rows in the order of index.csv)
  -> outputs/p1/emb/index.csv   (row_id, split, SHA-1 key of each field's text)
  -> outputs/p1/emb/meta.json   (encoder names and revisions, max length, truncation counts, device, time)

Two frozen encoders (methods/_p1_emb.py: ENCODERS), never trained on our data, encode three fields (question,
direct response, question + response) of train, validation and test. The embeddings are a fixed function of the
text, so computing them for all splits at once is leakage-free; no outcome column is read and the validation
outcomes are never looked at (only the text of the validation rows is encoded, so that a later, separately
authorised use would not need to re-encode). Three poolings over the last-layer token embeddings: masked mean,
masked max, and the first ([CLS]) token. Texts longer than the encoder's maximum sequence length are truncated;
the number of truncated texts is recorded. The GPU is used only here (CUDA_VISIBLE_DEVICES=0 if available).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from methods._p1_emb import EMB_DIR, ENCODERS, FIELDS, POOLINGS, cache_path, field_text, text_key  # noqa: E402

BATCH = 32
REVISIONS = {"minilm": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",   # Hugging Face commits used for the report
             "bge": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"}


def all_rows() -> pd.DataFrame:
    """Text and ids of every row of train, validation and test (no outcome column is kept)."""
    train, val, test = H.load_data(Path(__file__).resolve().parents[1] / "data")
    keep = ["row_id", "split", "question", "direct_response_text"]
    return pd.concat([f[keep] for f in (train, val, test)], ignore_index=True)


def encode(model, texts, device) -> tuple[dict, int]:
    """Mean, max and CLS pooling of the last-layer token embeddings of ``texts`` (empty text -> zeros).

    Returns:
        ({pooling: (n, d) array}, number of texts truncated at the encoder's max_seq_length).
    """
    tok, enc, max_len = model.tokenizer, model[0].auto_model, model.max_seq_length
    d = enc.config.hidden_size
    out = {p: np.zeros((len(texts), d), dtype=np.float32) for p in POOLINGS}
    n_trunc = sum(len(tok(t, add_special_tokens=True)["input_ids"]) > max_len for t in texts if t.strip())
    nonempty = [i for i, t in enumerate(texts) if t.strip()]
    enc.eval()
    with torch.no_grad():
        for s in range(0, len(nonempty), BATCH):
            ids = nonempty[s:s + BATCH]
            b = tok([texts[i] for i in ids], padding=True, truncation=True, max_length=max_len,
                    return_tensors="pt").to(device)
            h = enc(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
            mx = h.masked_fill(m == 0, float("-inf")).max(1).values
            for p, v in (("mean", mean), ("max", mx), ("cls", h[:, 0])):
                out[p][ids] = v.float().cpu().numpy()
    return out, int(n_trunc)


if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer
    torch.manual_seed(H.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = all_rows()
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    index = rows[["row_id", "split"]].copy()
    for f in FIELDS:
        index[f"key_{f}"] = [text_key(t) for t in field_text(rows, f)]
    index.to_csv(EMB_DIR / "index.csv", index=False)
    import sentence_transformers
    meta = {"device": device, "torch": torch.__version__, "sentence_transformers": sentence_transformers.__version__, "n_rows": len(rows), "encoders": {}}
    for short, name in ENCODERS.items():
        t0 = time.time()
        model = SentenceTransformer(name, device=device, revision=REVISIONS[short])
        info = {"name": name, "max_seq_length": int(model.max_seq_length), "revision": REVISIONS[short],
                "dim": int(model[0].auto_model.config.hidden_size), "truncated": {}}
        for f in FIELDS:
            texts = list(field_text(rows, f))
            pooled, n_trunc = encode(model, texts, device)
            info["truncated"][f] = {"n": n_trunc, "of": int(sum(bool(t.strip()) for t in texts))}
            for p, mat in pooled.items():
                np.save(cache_path(short, f, p), mat)
        info["seconds"] = round(time.time() - t0, 1)
        meta["encoders"][short] = info
        print(short, json.dumps(info), flush=True)
        del model
    (EMB_DIR / "meta.json").write_text(json.dumps(meta, indent=1))

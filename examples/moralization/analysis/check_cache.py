"""Cached vs full pass on MPS (bf16): order dependence, size of the difference relative to the between-span spread,
class-logit agreement, and time per pass.
Usage: python check_cache.py <npz dir of the span run (holds spans.json)> <model dir> [device] [profile]"""
import sys, json, time
from pathlib import Path
import numpy as np, torch
NPZ, M = sys.argv[1], sys.argv[2]
DEVICE = sys.argv[3] if len(sys.argv) > 3 else "mps"
from diagnose_sae.models import get_profile
P = get_profile(sys.argv[4] if len(sys.argv) > 4 else None)
from diagnose_sae.extract import load_model, read_last, PrefixCache
from diagnose_sae.prompts import span_prefix_and_tail
from diagnose_sae.readout import label_token_groups
src = open(Path(__file__).resolve().parent.parent / "foundations_document" / "extract_mf.py").read(); ns = {}
exec(src[src.index("FOUNDATIONS = "): src.index("Q_MULTI")], ns)
MANUAL, F = ns["MANUAL"], ns["FOUNDATIONS"]
items = json.load(open(Path(NPZ) / "spans.json"))
rng = np.random.default_rng(0); pick = rng.choice(len(items), 20, replace=False)
Q = ("Welcher moralische Wert wird an der markierten Stelle angeführt? Antworte mit genau einem Wert aus der "
     "Liste, genau so geschrieben wie dort, und gib sonst nichts aus.\nAntwort:")
model, tok = load_model(M, device=DEVICE)
prefix, tail = span_prefix_and_tail(tok, MANUAL, P)
g = label_token_groups(F, tok)
pc = PrefixCache(model, prefix)
A1, A2, L1, L2, t1, t2 = [], [], [], [], 0, 0
for k in pick:
    sfx = tok("Textausschnitt:\n" + items[k]["marked"] + "\n\n" + Q + tail, add_special_tokens=False)["input_ids"]
    t = time.time(); a1, l1 = read_last(model, prefix + sfx, layer=P.layer); t1 += time.time() - t
    t = time.time(); a2, l2 = read_last(model, sfx, layer=P.layer, prefix=pc); t2 += time.time() - t
    A1.append(a1.numpy()); A2.append(a2.numpy())
    L1.append([float(torch.logsumexp(l1[x], 0)) for x in g]); L2.append([float(torch.logsumexp(l2[x], 0)) for x in g])
# order dependence: first picked span again, after the others
k = pick[0]
sfx = tok("Textausschnitt:\n" + items[k]["marked"] + "\n\n" + Q + tail, add_special_tokens=False)["input_ids"]
a3, _ = read_last(model, sfx, layer=P.layer, prefix=pc)
A1, A2, L1, L2 = map(np.array, (A1, A2, L1, L2))
C1, C2 = A1 - A1.mean(0), A2 - A2.mean(0)
print("cached call repeated after 19 others: max|d|", float(np.abs(a3.numpy() - A2[0]).max()))
print("rel diff raw", float(np.linalg.norm(A1 - A2) / np.linalg.norm(A1)),
      "rel diff of between-span (centred) part", float(np.linalg.norm(C1 - C2) / np.linalg.norm(C1)))
print("corr of centred activations", float((C1 * C2).sum() / np.linalg.norm(C1) / np.linalg.norm(C2)))
D1, D2 = L1 - L1.mean(1, keepdims=True), L2 - L2.mean(1, keepdims=True)
print("class-logit (centred) max|d|", float(np.abs(D1 - D2).max()), "sd across spans", float(D1.std(0).mean()),
      "argmax agree", float((L1.argmax(1) == L2.argmax(1)).mean()))
print(f"s/pass full {t1/20:.2f} cached {t2/20:.2f}")

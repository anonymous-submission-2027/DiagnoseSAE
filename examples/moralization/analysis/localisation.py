"""Localisation test for one six-way npz: pairs of expressions in the same snippet with different first foundations."""
import json, sys, collections, itertools
import numpy as np
npzdir, arm = sys.argv[1], sys.argv[2]
sp = json.load(open(f"{npzdir}/spans.json")); z = np.load(f"{npzdir}/{arm}.npz", allow_pickle=True)
classes = list(z["classes"]); ans = np.array([classes[i] for i in z["class_logits"].argmax(1)])
by = collections.defaultdict(list)
for i, s in enumerate(sp): by[s["instance"]].append(i)
pairs = [(a, b) for ix in by.values() for a, b in itertools.combinations(ix, 2)
         if sp[a]["foundations"][0] != sp[b]["foundations"][0] and sp[a]["foundations"][0] not in sp[b]["foundations"] and sp[b]["foundations"][0] not in sp[a]["foundations"]]
differ = np.mean([ans[a] != ans[b] for a, b in pairs]); both = np.mean([ans[a] == sp[a]["foundations"][0] and ans[b] == sp[b]["foundations"][0] for a, b in pairs])
maj_acc, mark_acc, leak, ch = [], [], [], []
for a, b in pairs:
    inst = sp[a]["instance"]; fs = [sp[i]["foundations"][0] for i in by[inst]]; maj = collections.Counter(fs).most_common(1)[0][0]
    for i in (a, b):
        maj_acc.append(maj == sp[i]["foundations"][0]); mark_acc.append(ans[i] == sp[i]["foundations"][0])
        if ans[i] != sp[i]["foundations"][0]:
            present = {f for k in by[inst] for f in sp[k]["foundations"]} - set(sp[i]["foundations"])
            leak.append(ans[i] in present); ch.append(len(present) / 5)
gold1 = np.array([s["foundations"][0] for s in sp]); acc_all = float(np.mean(ans == gold1))
print(f"{arm:13s} pairs {len(pairs)} | answers differ {differ:.2f} | both right {both:.2f} | per-span acc on pairs {np.mean(mark_acc):.2f} (snippet-majority {np.mean(maj_acc):.2f}) | wrong = elsewhere {np.mean(leak):.2f} (chance {np.mean(ch):.2f}) | top-1 acc all spans {acc_all:.2f}")

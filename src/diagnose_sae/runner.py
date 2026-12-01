"""Run the ladder on your own task from a task file (YAML), with a data loader you write and a
prompt file (`prompts.load_prompts`). Two steps: `extract` (GPU; the model is run once per
document and arm, the read-position activations go to <out>/npz/<arm>.npz) and `ladder` (CPU;
<out>/results/<arm>.json). The command `diagnose-sae` wraps both (`cli.py`).

    loader: loader.py:binary            # "<file.py>:<function>" (path relative to this file) or "<module>:<function>"
    loader_args:                        # keyword arguments of the loader; ${VAR} is read from the environment
      data: ${CORPUS}                   #   (block style: `{data: ${CORPUS}}` is not valid YAML)
    prompts: prompts/binary.yaml        # the prompt file; arms: [manual, basic] restricts the arms (default: all)
    unit: document                      # or span: items carry start / end (character offsets into text)
    model:
      profile: google/gemma-4-E4B-it
      dir: ${MODEL_DIR}
      device: mps
    extract: {n_miss: 5, prefix_cache: true}
    ladder: {n_perm: 2000, n_cov: 1000, n_gain_perm: 200, seed: 0, folds: {n_splits: 4, n_repeats: 3}}
    out: ../../results/moralization/gemma/binary

The loader returns a list of items: {id, text, label, group?}. `label` is a class name (as the prompt
lists it) or, for a multi-label item, a list of class names; `group` (for example the genre) is the
stratum of the permutation nulls and the regression. A span item adds `start` and `end`; the text is
shown with the span marked between [[ and ]], and {span} in the template is the span's text. Any
other scalar field of an item (a split, an instance id) is stored alongside.

The gold label of an arm follows from the item's label and the arm's prompt: a yes/no arm expanded
over `for_each` (yn_{name}) is "yes" when the name is among the item's labels; otherwise the label
(or the labels joined with "|") is the gold as written.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .prompts import CLOSE, OPEN, PromptSpec, load_prompts, span_prefix_and_tail

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand(x):
    if isinstance(x, str):
        def sub(m):
            if m.group(1) not in os.environ:
                raise KeyError(f"environment variable {m.group(1)} is not set (used in the task file)")
            return os.environ[m.group(1)]
        return _ENV.sub(sub, x)
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_expand(v) for v in x]
    return x


@dataclass
class Task:
    path: Path
    cfg: dict

    @property
    def root(self) -> Path:
        return self.path.parent

    def resolve(self, p: str | Path) -> Path:
        p = Path(_expand(str(p)))
        return p if p.is_absolute() else (self.root / p)

    @property
    def unit(self) -> str:
        u = self.cfg.get("unit", "document")
        assert u in ("document", "span"), f"unit must be document or span, not {u!r}"
        return u

    @property
    def out(self) -> Path:
        return self.resolve(self.cfg.get("out", "results"))

    @property
    def model(self) -> dict:
        return _expand(self.cfg.get("model") or {})

    @property
    def ladder(self) -> dict:
        return self.cfg.get("ladder") or {}

    @property
    def extract(self) -> dict:
        return self.cfg.get("extract") or {}

    def prompts(self) -> dict[str, PromptSpec]:
        specs = load_prompts(self.resolve(self.cfg["prompts"]))
        arms = self.cfg.get("arms")
        if arms:
            missing = [a for a in arms if a not in specs]
            assert not missing, f"arms {missing} are not in {self.cfg['prompts']}"
            specs = {a: specs[a] for a in arms}
        return specs


def load_task(path: str | Path) -> Task:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    for k in ("loader", "prompts"):
        assert k in cfg, f"{path}: `{k}` is required"
    return Task(path, cfg)


def load_items(task: Task, limit: int = 0) -> list[dict]:
    """The task's items from its loader: [{id, text, label, group?, (start, end)?, ...}]."""
    mod, fn = task.cfg["loader"].rsplit(":", 1)
    if mod.endswith(".py"):
        p = task.resolve(mod)
        spec = importlib.util.spec_from_file_location(p.stem, p)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(mod)
    items = list(getattr(module, fn)(**_expand(task.cfg.get("loader_args") or {})))
    if limit:
        items = items[:limit]
    need = ("id", "text", "label") + (("start", "end") if task.unit == "span" else ())
    for k in need:
        assert all(k in it for it in items), f"every item needs `{k}`"
    for it in items:
        if task.unit == "span":
            it.setdefault("span_text", it["text"][it["start"]:it["end"]])
            it.setdefault("marked", it["text"][:it["start"]] + OPEN + it["span_text"] + CLOSE + it["text"][it["end"]:])
    return items


def arm_gold(spec: PromptSpec, label) -> str:
    """The gold of one item for one arm (module docstring)."""
    if isinstance(label, (list, tuple, set)):
        if spec.yesno:
            keys = set(spec.slots.values()) or {spec.classes[0]}
            return spec.classes[0] if any(k in label for k in keys) else spec.classes[1]
        return "|".join(label)
    return str(label)


def _scalar_columns(items: list[dict], skip: set[str]) -> dict[str, np.ndarray]:
    cols = {}
    for k in items[0]:
        if k in skip:
            continue
        vals = [it.get(k) for it in items]
        if all(isinstance(v, (str, int, float, bool)) for v in vals):
            cols[k] = np.array(vals)
    return cols


def extract(task: Task, arms: list[str] | None = None, *, limit: int = 0, model_dir: str | None = None,
            device: str | None = None, profile: str | None = None, out: Path | None = None,
            n_miss: int | None = None, prefix_cache: bool | None = None) -> Path:
    """Run the model once per item and arm; write <out>/npz/<arm>.npz, texts.json (and spans.json)."""
    import torch

    from .extract import PrefixCache, coverage_check, load_model, read_last
    from .models import get_profile
    from .readout import label_token_groups

    m = task.model
    P = get_profile(profile or m.get("profile", "google/gemma-4-E4B-it"))
    model_dir = model_dir or m.get("dir") or P.name
    device = device or m.get("device", "cuda:0")
    n_miss = task.extract.get("n_miss", 5) if n_miss is None else n_miss
    prefix_cache = task.extract.get("prefix_cache", True) if prefix_cache is None else prefix_cache
    unit = task.unit
    items = load_items(task, limit)
    specs = task.prompts()
    arms = arms or list(specs)
    outdir = (Path(out) if out else task.out) / "npz"
    outdir.mkdir(parents=True, exist_ok=True)
    print(len(items), "items;", "arms", arms, flush=True)

    model, tok = load_model(model_dir, device=device)
    LAST = P.layer
    assert LAST == model.config.get_text_config().num_hidden_layers - 1, "profile does not match the model"
    # the token frame of the ladder's token null: every item's text (one copy per text)
    texts = list(dict.fromkeys(it["text"] for it in items))
    json.dump(texts, open(outdir / "texts.json", "w"), ensure_ascii=False)
    if unit == "span":
        json.dump(items, open(outdir / "spans.json", "w"), ensure_ascii=False, indent=0)
    reserved = {"text", "label", "marked", "id", "group", "A", "class_logits", "prior_class_logits", "prior_A", "n_tok", "top5",
                "top_token", "ids", "gold", "multi_label", "classes", "template", "manual", "yesno", "model", "device", "layer",
                "unit", "arm", "task", "prefix_cache", "one_char", "top1_in_groups", "coverage", "miss_examples"}
    cols = _scalar_columns(items, skip=reserved)      # the loader's other scalar fields (split, instance, ...)

    for arm in arms:
        spec = specs[arm]
        classes = spec.classes
        groups = label_token_groups(classes, tok, one_char=spec.one_char, listed=spec.listed)
        print(arm, "last block", LAST, "label token groups",
              {c: [tok.decode([i]) for i in g] for c, g in zip(classes, groups)}, flush=True)
        t0 = time.time()
        if unit == "span":
            prefix, tail = span_prefix_and_tail(tok, spec.manual, P)
            pc = PrefixCache(model, prefix) if prefix_cache else None
            unmarked = bool(spec.extra.get("unmarked", False))
            instr = f"\n\n{spec.answer_instruction}" if spec.answer_instruction else ""

            def ids_of(k, _tail=tail, _unmarked=unmarked, _instr=instr):
                it = items[k]
                body = spec._fill(spec.template, {"article": it["text"] if _unmarked else it["marked"], "span": it["span_text"]})
                return tok(body + _instr + _tail, add_special_tokens=False)["input_ids"]

            def read(k):
                sfx = ids_of(k)
                act, logits = read_last(model, sfx, layer=LAST, prefix=pc) if pc is not None else read_last(model, prefix + sfx, layer=LAST)
                return act, logits, len(prefix) + len(sfx)

            full_ids = lambda k: prefix + ids_of(k)
            prior_ids = spec.prior_ids(tok, P, span="…")
        else:
            def read(k):
                ids = spec.ids(tok, items[k]["text"], P)
                act, logits = read_last(model, ids, layer=LAST)
                return act, logits, len(ids)

            full_ids = lambda k: spec.ids(tok, items[k]["text"], P)
            prior_ids = spec.prior_ids(tok, P)
        # content-free prior: the prompt with the article slot empty (the label-free correction of Decide)
        pa, pl = read_last(model, prior_ids, layer=LAST)
        prior = [float(torch.logsumexp(pl[g], 0)) for g in groups]
        A, L, n_tok, top5 = [], [], [], []
        for k in range(len(items)):
            act, logits, n = read(k)
            A.append(act.numpy()); n_tok.append(n)
            L.append([float(torch.logsumexp(logits[g], 0)) for g in groups])
            top5.append(logits.topk(5).indices.numpy())
            if k % 100 == 0 or k == len(items) - 1:
                el = time.time() - t0
                print(arm, k, f"{el:.0f}s", f"eta_arm {el / (k + 1) * (len(items) - k - 1):.0f}s", "n_tok", n,
                      "top", repr(tok.decode([int(top5[-1][0])])), flush=True)
        gold = [arm_gold(spec, it["label"]) for it in items]
        cov = coverage_check(model, tok, [int(t[0]) for t in top5], groups, full_ids, n_miss)
        top5 = np.stack(top5)
        np.savez(outdir / f"{arm}.npz", **cov, **cols, one_char=spec.one_char, A=np.stack(A).astype(np.float32),
                 class_logits=np.array(L, dtype=np.float32), prior_class_logits=np.array(prior, dtype=np.float32),
                 prior_A=pa.numpy(), n_tok=np.array(n_tok), top5=top5, top_token=top5[:, 0],
                 ids=np.array([str(it["id"]) for it in items]), group=np.array([str(it.get("group", "")) for it in items]),
                 gold=np.array(gold), multi_label=(not spec.yesno) and any(isinstance(it["label"], (list, tuple, set)) for it in items),
                 classes=np.array(classes), template=spec.template, manual=spec.manual, yesno=spec.yesno,
                 model=P.name, device=device, layer=LAST, unit=unit, arm=arm, task=task.path.name,
                 prefix_cache=bool(unit == "span" and prefix_cache))
        top_c = {}
        for t in top5[:, 0]:
            s = tok.decode([int(t)]); top_c[s] = top_c.get(s, 0) + 1
        print(arm, "done", f"{time.time() - t0:.0f}s", "prior", np.round(prior, 2).tolist(), "top tokens",
              sorted(top_c.items(), key=lambda kv: -kv[1])[:8], flush=True)
    return outdir


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def ladder(task: Task, arm: str, *, model_dir: str | None = None, out: Path | None = None, out_name: str | None = None,
           single: bool = False, n_perm: int | None = None, n_cov: int | None = None, n_gain_perm: int | None = None,
           seed: int | None = None) -> Path:
    """The ladder on one arm's npz; writes <out>/results/<arm>.json and returns its path.

    `single`: a multi-label arm read with each item's first label only (`label_first` of the item when the
    loader gives one, else the first of its labels); a sensitivity run that also gives the fitted-offset row."""
    import torch
    from transformers import AutoTokenizer

    from .diagnose import _reading, diagnose
    from .folds import make_folds
    from .ladder.decide import concept_swap
    from .models import get_profile
    from .readout import LabelReadout
    from .sae import load_unembedding
    from .stats import strat_boot

    L = task.ladder
    n_perm = L.get("n_perm", 2000) if n_perm is None else n_perm
    n_cov = L.get("n_cov", 1000) if n_cov is None else n_cov
    n_gain_perm = L.get("n_gain_perm", 200) if n_gain_perm is None else n_gain_perm
    seed = L.get("seed", 0) if seed is None else seed
    folds = L.get("folds") or {}
    base = Path(out) if out else task.out
    npzdir = base / "npz"
    spec = task.prompts()[arm]
    z = np.load(npzdir / f"{arm}.npz", allow_pickle=False)
    unit = str(z["unit"]) if "unit" in z else task.unit
    A, n_tok = z["A"], z["n_tok"]
    group = z["group"] if "group" in z else z["genre"]          # `genre`: files of the first trial
    groups = group.tolist() if any(group.tolist()) else None
    classes = z["classes"].tolist()
    yesno = bool(z["yesno"]) if "yesno" in z else spec.yesno
    multi = (not yesno) and (bool(z["multi_label"]) if "multi_label" in z else any("|" in g for g in z["gold"].tolist()))
    labels = [g.split("|") for g in z["gold"].tolist()] if multi else z["gold"].tolist()
    items = json.load(open(npzdir / "spans.json")) if unit == "span" else None
    if single:
        assert multi, "--single needs a multi-label arm"
        labels = [it.get("label_first", (it["label"] if isinstance(it["label"], str) else it["label"][0])) for it in items] if items \
            else [y[0] for y in labels]
        multi = False
    model_dir = model_dir or task.model.get("dir") or str(z["model"])
    tok = AutoTokenizer.from_pretrained(model_dir)
    P = get_profile(str(z["model"]))                       # the model the npz was extracted with
    readout = LabelReadout(Path(model_dir), classes, tok, profile=P, one_char=str(z["one_char"]) if "one_char" in z else "drop")
    _d = float(np.abs(readout.class_logits(torch.as_tensor(A[:20], dtype=torch.float64)).numpy() - z["class_logits"][:20]).max())
    assert _d < 1.0, f"readout off the stored logits by {_d:.2f}: the model dir does not match {P.name}"
    E, _ = load_unembedding(model_dir, P)
    tpath = npzdir / "texts.json"
    texts = json.load(open(tpath if tpath.exists() else npzdir / f"{arm}.texts.json"))
    frame = np.unique(np.concatenate([tok(t, add_special_tokens=False)["input_ids"] for t in texts]))
    covariates = [np.log(n_tok)]
    prior = z["prior_class_logits"].astype(float) if "prior_class_logits" in z else None
    coverage = float(z["coverage"]) if "coverage" in z else None
    common = dict(readout=readout, E=E.numpy(), tok=tok, classes=classes, frame_ids=frame, yesno=True if yesno else None,
                  groups=groups, covariates=covariates, prior_scores=prior, n_perm=n_perm, n_cov=n_cov,
                  n_gain_perm=n_gain_perm, coverage=coverage, seed=seed, n_splits=folds.get("n_splits", 4),
                  n_repeats=folds.get("n_repeats", 3))
    t0 = time.time()
    if unit == "span":
        # spans of one instance share a fold (one assignment for every arm), donors and controls come from another
        # instance, and the swap's interval is over spans within group; an instance-level interval is added
        inst = z["ids"]
        fpath = npzdir / "assign.npy"
        if fpath.exists():
            assign = np.load(fpath)
        else:
            assign = make_folds([it["label"] for it in items], groups=inst.tolist(), seed=seed,
                                n_splits=common["n_splits"], n_repeats=common["n_repeats"])
            np.save(fpath, assign)
        d = diagnose(A, labels, assign=assign, swap=False, **common)
        t1 = time.time()
        idx = {c: k for k, c in enumerate(classes)}
        gold = [sorted(idx[c] for c in y) if multi else [idx[y]] for y in labels]
        sw = concept_swap(A.astype(np.float64), gold, assign, multi, lambda X, i: readout.np(X), np.random.default_rng([seed, 3]),
                          n_donors=5, groups=inst, unit="item", strata=group)
        pairs = sw.pop("pairs"); sw.pop("clean_answer", None)
        own = np.unique(pairs["item"])
        per = np.array([pairs["specific"][pairs["item"] == u].mean() for u in own])
        eff_i, ci_i = strat_boot(per, units=inst[own], strata=group[own])
        sw["ci_unit"] = "spans within group"
        sw["instance_level"] = {"specific": eff_i, "specific_ci": ci_i, "unit": "instances within group (strat_boot)"}
        sw["donor_rule"] = "donor and control from another instance (groups=instance id); 5 donors per held-out span"
        d.decide = sw
        d.verdicts["decide"] = "decided" if sw["specific_ci"][0] > 0 else "not decided"
        d.verdicts["reading"] = _reading(d.verdicts)
        print(f"ladder done in {time.time() - t0:.0f}s (swap {time.time() - t1:.0f}s)", flush=True)
    else:
        d = diagnose(A, labels, **common)
        print(f"ladder done in {time.time() - t0:.0f}s", flush=True)
    rep = d.report()
    print(rep)
    S = readout.np(A)
    raw = S.argmax(1)
    gsets = [set(y) if multi else {y} for y in labels]
    extra = {"raw_answer_share": {c: float((raw == k).mean()) for k, c in enumerate(classes)},
             "gold_share": {c: float(np.mean([c in g for g in gsets])) for c in classes},
             "n_items": int(len(A)), "n_multi_label": int(sum(len(g) > 1 for g in gsets))}
    if unit == "span":
        extra["n_instances"] = int(len(np.unique(z["ids"])))
        print(f"           swap, instance-level interval: {eff_i:+.2f} [{ci_i[0]:+.2f}, {ci_i[1]:+.2f}] (instances within group)")
    if not yesno:
        extra["top1_in_gold"] = float(np.mean([classes[r] in g for r, g in zip(raw, gsets)]))
        conf = {c: {c2: 0 for c2 in classes} for c in classes}   # rows: gold (each gold label of the item), cols: answer
        for r, g in zip(raw, gsets):
            for c in g:
                conf[c][classes[r]] += 1
        extra["answer_by_gold"] = conf
    with torch.no_grad():
        Zc = readout.class_logits(torch.as_tensor(A[:50], dtype=torch.float64)).numpy()
    extra["readout_check_50"] = {"max_abs_diff": float(np.abs(Zc - z["class_logits"][:50]).max()),
                                 "argmax_agree": float((Zc.argmax(1) == z["class_logits"][:50].argmax(1)).mean())}
    outp = base / "results" / f"{out_name or arm}.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"readout": d.readout, "perceive_deliver": _clean(d.perceive_deliver), "deliver_two_sided": _clean(d.deliver),
               "decide": _clean(d.decide), "calibration": _clean(d.calibration), "logit_range": _clean(d.logit_range),
               "verdicts": d.verdicts, "coverage": d.coverage, "n": int(len(A)), "classes": classes, "extra": _clean(extra),
               "report": rep, "seconds": time.time() - t0,
               "_spec": {"task": task.path.name, "arm": arm, "npz": f"{arm}.npz", "unit": unit, "n_perm": n_perm, "n_cov": n_cov,
                         "n_gain_perm": n_gain_perm, "seed": seed, "groups": "item group" if groups else None,
                         "covariates": "log n_tok", "yesno": yesno, "multi_label": multi, "single_label_variant": single,
                         **({"folds": "make_folds(labels, groups=instance)", "swap": "concept_swap(groups=instance, unit=item, strata=group)"}
                            if unit == "span" else {})}},
              open(outp, "w"), indent=1, ensure_ascii=False, default=str)
    print("wrote", outp)
    return outp

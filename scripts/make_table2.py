"""Table 2 of the paper (view fusion vs the mean of views, base recipe, n = 2,147) from results/*.json.
The JSONs are written by reproduce/07_final_set.sh. Run from the repo root:
    python scripts/make_table2.py            -> tables/table2_view_fusion.tex (+ printed)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")
J = lambda f: json.load(open(os.path.join(R, f)))

fcv, rsf, tmc, n3, mut = J("fusion_cv.json"), J("rsf.json"), J("tmc.json"), J("next3.json"), J("mutual_cv.json")
REF = fcv["strategies"]["late_score: mean"]["pooled_auc"]


def fc(k):
    s = fcv["strategies"][k]
    return s["pooled_auc"], s["delta_vs_mean"]["delta"], s["delta_vs_mean"]["ci95"]


def boot(v, auc_key="test"):
    a = v[auc_key]["estimate"] if auc_key == "test" else v[auc_key]
    d = v["vs_mean_of_views"]
    return a, d["estimate"], d["ci95"]


def n3v(group, k):
    return boot(n3[group]["variants"][k], "pooled_test_auc")


def mutual(lam="1"):
    v = mut["lambdas"][lam]["prob_mean"]
    return v["pooled_auc"], v["vs_baseline"]["delta"], v["vs_baseline"]["ci95"]


ex = J("final_set_extra.json")
QMF = tuple(ex["qmf_gated_conf"][k] for k in ("auc", "delta", "ci95"))
XVIEW = tuple(ex["xview_tuned_lr_hi"][k] for k in ("auc", "delta", "ci95"))

LEFT = [("Score level", None),
        ("Mean of views (reference)", (REF, None, None)),
        ("Confidence-gated mean (QMF)", QMF),
        ("Logistic stacking (OOF logits)", boot(rsf["variants"]["stack_oof"])),
        ("Reliability-supervised (RSF)", boot(rsf["variants"][rsf["selected"]])),
        ("TMC, separate views", boot(tmc["fusion"]["tmc_separate"])),
        ("Frozen-feature", None),
        ("Softmax view gate", n3v("gmu", "gate-val")),
        ("Gated multimodal unit", n3v("gmu", "gmu-val")),
        ("Training-time", None),
        ("Cross-view mutual distillation", mutual("1"))]
RIGHT = [("Joint training", None),
         ("Pooled-feature concatenation", fc("late_feature: concat")),
         ("Gated-attention MIL pooling", fc("late_feature: attention")),
         ("Gated attention + view dropout", n3v("vdrop_gated", "gated p=0.4")),
         ("Cross-view spatial attention", XVIEW),
         ("CLS transformer, all tokens", fc("late_feature: cls_tf")),
         ("Fusion-bottleneck tokens", fc("late_feature: bottleneck")),
         ("TMC, joint", boot(tmc["fusion"]["tmc_joint"])),
         ("Per-view init + cross-attn. + aux.", n3v("mv", "mv-perview-xattn-aux0.5"))]


def cell(item):
    name, v = item
    if v is None:
        return rf"\multicolumn{{3}}{{l}}{{\textit{{{name}}}}}"
    a, d, ci = v
    if d is None:
        return rf"\quad {name} & {a:.3f} & --"
    star = "$^{*}$" if not (ci[0] <= 0 <= ci[1]) else ""
    ds = f"{d:+.3f}"
    ds = "0.000" if ds in ("+0.000", "-0.000") else ds
    return rf"\quad {name} & {a:.3f} & {ds}{star}"


rows = []
for i in range(max(len(LEFT), len(RIGHT))):
    l = cell(LEFT[i]) if i < len(LEFT) else "& &"
    r = cell(RIGHT[i]) if i < len(RIGHT) else "& &"
    rows.append(f"{l} & {r}\\\\")
os.makedirs(os.path.join(HERE, "..", "tables"), exist_ok=True)
open(os.path.join(HERE, "..", "tables", "table2_view_fusion.tex"), "w").write("\n".join(rows) + "\n")
print(f"reference {REF:.4f}")
print("\n".join(rows))

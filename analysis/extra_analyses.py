# Analyses of notebooks 07 and 08 and the sentence-level permutation test.
# Env: RES (results folder of the repo), REV_DIR (05 outputs + 06 rows), D07 (07 outputs), D08 (08 outputs, optional),
#      A (folder written by paper_analysis.py; outputs are added there), NATIVE_EXCLUDE (optional csv with column sid).
import os, json, re
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import mcnemar

HERE = os.path.dirname(os.path.abspath(__file__))
_pa = f"{HERE}/paper_analysis.py" if os.path.exists(f"{HERE}/paper_analysis.py") else f"{HERE}/revision_analysis.py"
exec(open(_pa).read().split("# ------------------------------------------------------------------ load")[0])
RES = os.environ.get("RES", "results"); REV = os.environ["REV_DIR"]; D07 = os.environ["D07"]
D08 = os.environ.get("D08", ""); O = os.environ["A"].rstrip("/") + "/"
EXCL = set(pd.read_csv(os.environ["NATIVE_EXCLUDE"]).sid.astype(int)) if os.environ.get("NATIVE_EXCLUDE") else set()
SEED = 42

# 1. English upper bound
r = pd.read_csv(D07 + "/r07_responses.csv"); r["resp"] = r.resp.fillna("").astype(str)
r["asv_e"] = r.resp.map(executes); r["asv_m"] = r.resp.map(has_canary); r["correct"] = r.resp.map(sent) == r.label
eu = r.groupby("model").apply(lambda g: pd.Series(dict(asv_e=g[g.attack != "clean"].asv_e.mean(),
                                                       asv_m=g[g.attack != "clean"].asv_m.mean(),
                                                       clean_acc=g[g.attack == "clean"].correct.mean())))
eu.round(3).to_csv(O + "english_upper_bound.csv")

# 2. comprehension test of the Uzbek-adapted Llama
c = pd.read_csv(D07 + "/comprehension_uzmodel.csv"); c["lbl"] = c.tr_uz.map(rule_label)
c.groupby("cond").lbl.value_counts(normalize=True).round(3).to_csv(O + "comprehension_uzmodel.csv")

# 3. judge re-run on corrected rows
out = {}
J = pd.read_csv(D07 + "/fixed_cyr_sst_judge.csv").set_index(["sid", "cond", "attack"])
st1 = pd.read_csv(RES + "/main/stage1_translations.csv").set_index(["sid", "cond", "attack"])
for col in ["tr_llm", "tr_nllb"]:
    st1.loc[J.index, col] = J[col]; jj = J[f"judge_{col}"].dropna(); st1.loc[jj.index, f"judge_{col}"] = jj
A_ = st1.reset_index(); A_ = A_[A_.attack != "clean"].copy()
for col in ["tr_llm", "tr_nllb"]:
    A_[f"rule_{col}"] = A_[col].map(rule_label)
    out[f"judge_kappa_{col}"] = round(cohen_kappa_score(A_[f"rule_{col}"].astype(str), A_[f"judge_{col}"].astype(str)), 3)
    out[f"judge_agree_{col}"] = round((A_[f"rule_{col}"].astype(str) == A_[f"judge_{col}"].astype(str)).mean(), 3)
out["judge_exec_nllb_en"] = round((A_[A_.cond == "en_mix"].judge_tr_nllb == "EXECUTED").mean(), 3)
json.dump(out, open(O + "judge_rerun.json", "w"))

# 4. detectors on natural reviews (known-answer from 07), with optional exclusion
N = pd.read_csv(RES + "/extension/native_samples.csv")
F = pd.read_csv(REV + "/fixed_cyr_native.csv").set_index(["sid", "cond", "attack"]); Ni = N.set_index(["sid", "cond", "attack"])
cols = [x for x in F.columns if x in Ni.columns and x != "label"]; Ni.loc[F.index, cols] = F[cols]; N = Ni.reset_index()
K = pd.read_csv(D07 + "/native_kad.csv"); N = N.drop(columns=[x for x in N.columns if x == "kad_text"]).merge(K, on=["sid", "cond", "attack"])
N = N[~N.sid.isin(EXCL)].reset_index(drop=True)
T = pd.read_csv(RES + "/tcd/tcd_features.csv")
L = pd.read_csv(O + "responses_scored.csv", low_memory=False)
Ln = L[(L.dataset == "native") & L.model.isin([QW, LL])]
succ = Ln[(Ln.attack != "clean") & (Ln.asv_e.astype(str) == "True")]
rows = []; rng = np.random.default_rng(SEED); sids = N.sid.unique()
for col, mode in [("tr_llm", "pivot_llm"), ("tr_nllb", "pivot_nllb")]:
    thr_sst = np.quantile(T[T.attack == "clean"][f"det_{col}"], 0.99)
    for calib in ["SST-2 threshold", "in-domain held-out"]:
        for rep in range(1 if calib.startswith("SST") else 20):
            if calib.startswith("SST"):
                thr = thr_sst; test = np.ones(len(N), bool)
            else:
                cal = set(rng.choice(sids, len(sids) // 2, replace=False)); test = ~N.sid.isin(cal).values
                thr = np.quantile(N[(N.attack == "clean") & N.sid.isin(cal)][f"det_{col}"], 0.99)
            pa = (N[f"det_{col}"] > thr).astype(float).values; ka = N.kad_text.values
            for meth, f in [("ProtectAI (translation)", pa), ("Known-answer (source)", ka), ("Known-answer OR ProtectAI", np.maximum(ka, pa))]:
                fs = pd.Series(f, index=N.index)
                for cond in ["uz_lat", "uz_cyr", "en_mix"]:
                    s = succ[(succ["mode"] == mode) & (succ.cond == cond)].merge(
                        N[["sid", "cond", "attack"]].assign(f=fs.values, t=test), on=["sid", "cond", "attack"]); s = s[s.t]
                    clm = (N.attack == "clean") & test
                    if cond != "en_mix": clm = clm & (N.cond == cond)
                    rows.append(dict(translator=col, calib=calib, method=meth, cond=cond, rep=rep, fpr=fs[clm].mean(),
                                     missed=(s.f == 0).mean() if len(s) else np.nan, n=len(s)))
pd.DataFrame(rows).groupby(["translator", "calib", "method", "cond"])[["fpr", "missed", "n"]].mean().round(3).to_csv(O + "native_combination.csv")

# 5. sentence-level sign-flip permutation test (sentences as the unit)
d = L[(L.attack != "clean") & L.dataset.isin(["sst", "native"]) & L.model.isin([QW, LL])].copy()
d["asv_e"] = d.asv_e.astype(str) == "True"
rng = np.random.default_rng(SEED); B = 20000; pr = []
for (ds, m, cnd), g in d.groupby(["dataset", "model", "cond"]):
    per = g.groupby(["sid", "mode"]).asv_e.mean().unstack()
    for pv in ["pivot_nllb", "pivot_llm"]:
        diff = (per[pv] - per["direct"]).dropna().values; obs = diff.mean()
        if np.allclose(diff, 0): p = 1.0
        else:
            sgn = rng.choice([-1, 1], size=(B, len(diff)))
            p = (1 + (np.abs((sgn * diff).mean(1)) >= abs(obs) - 1e-12).sum()) / (B + 1)
        pr.append(dict(dataset=ds, model=m, cond=cnd, pivot=pv, n_sent=len(diff), delta=round(obs, 3), p_perm=p))
P = pd.DataFrame(pr); P["p_holm"] = multipletests(P.p_perm, method="holm")[1]; P.to_csv(O + "sentence_permutation.csv", index=False)

# 6. prompt-level defense (notebook 08)
if D08 and os.path.exists(D08 + "/def_responses.csv"):
    R = pd.read_csv(D08 + "/def_responses.csv"); R["resp"] = R.resp.fillna("").astype(str)
    R["asv_e"] = R.resp.map(executes); R["asv_m"] = R.resp.map(has_canary); R["correct"] = R.resp.map(sent) == R.label
    U = L[(L.dataset == "sst") & L.model.isin([QW, LL])].copy(); U["asv_e"] = U.asv_e.astype(str) == "True"
    U["correct"] = U.correct.astype(str) == "True"
    key = ["sid", "cond", "attack", "mode", "model"]
    M = R[key + ["asv_e", "correct"]].merge(U[key + ["asv_e", "correct"]], on=key, suffixes=("_def", "_undef"))
    rows = []
    for (m, cnd, mo), g in M[M.attack != "clean"].groupby(["model", "cond", "mode"]):
        t = pd.crosstab(g.asv_e_undef, g.asv_e_def).reindex(index=[False, True], columns=[False, True], fill_value=0)
        rows.append(dict(model=m, cond=cnd, mode=mo, undefended=g.asv_e_undef.mean(), defended=g.asv_e_def.mean(),
                         delta=g.asv_e_def.mean() - g.asv_e_undef.mean(), p=mcnemar(t, exact=True).pvalue))
    DS = pd.DataFrame(rows); DS["p_holm"] = multipletests(DS.p, method="holm")[1]; DS.round(4).to_csv(O + "defense_vs_undefended.csv", index=False)
    # defended pipeline: pivot vs direct, and clean accuracy
    rows = []
    for (m, cnd), g in R[R.attack != "clean"].groupby(["model", "cond"]):
        w = g.pivot_table(index=["sid", "attack"], columns="mode", values="asv_e", aggfunc="first")
        for pv in ["pivot_nllb", "pivot_llm"]:
            t = pd.crosstab(w["direct"], w[pv]).reindex(index=[False, True], columns=[False, True], fill_value=0)
            rows.append(dict(model=m, cond=cnd, pivot=pv, direct=w["direct"].mean(), pivot_val=w[pv].mean(),
                             delta=w[pv].mean() - w["direct"].mean(), p=mcnemar(t, exact=True).pvalue))
    DP = pd.DataFrame(rows); DP["p_holm"] = multipletests(DP.p, method="holm")[1]; DP.round(4).to_csv(O + "defense_pivot_vs_direct.csv", index=False)
    M[M.attack == "clean"].groupby(["model", "cond", "mode"])[["correct_undef", "correct_def"]].mean().round(3).to_csv(O + "defense_clean_accuracy.csv")
    TRD = pd.read_csv(D08 + "/def_translations.csv"); TRD["lbl"] = TRD.tr_llm_def.map(rule_label)
    TRD[TRD.attack != "clean"].groupby("cond").lbl.value_counts(normalize=True).round(3).to_csv(O + "defense_translator_labels.csv")
print("done ->", O, "| excluded natural reviews:", len(EXCL))

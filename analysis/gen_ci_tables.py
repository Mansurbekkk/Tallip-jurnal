# Writes the appendix confidence-interval tables (portrait) from the analysis outputs.
import sys, pandas as pd
A, OUT = sys.argv[1], sys.argv[2]
MN = {"qwen2_5_7b_instruct": "Qwen2.5-7B", "llama_3_1_8b_instruct": "Llama-3.1-8B"}
CN = {"uz_lat": "Uzbek Latin", "uz_cyr": "Uzbek Cyrillic", "en_mix": "English injection"}
PN = {"pivot_nllb": "NLLB", "pivot_llm": "Qwen translator", "pivot_llama": "Llama translator"}
def f(x): return f"{x:.3f}".replace("-", "$-$")
def sg(x): return ("+" if x > 0 else "") + f(x) if x != 0 else "0.000"
def table(name, caption, label, extra=None):
    e = pd.read_csv(f"{A}/stats_{name}_asv_e.csv"); m = pd.read_csv(f"{A}/stats_{name}_asv_m.csv")
    e = e[e.attack == "ALL"]; m = m[m.attack == "ALL"]
    if extra is not None: e = pd.concat([e, extra], ignore_index=True)
    rows = []
    for mo in MN:
        for c in CN:
            d = e[(e.model == mo) & (e.cond == c)]
            dm = m[(m.model == mo) & (m.cond == c)].iloc[0]
            rows.append(f"{MN[mo]} & {CN[c]} & Direct & {f(d['direct'].iloc[0])} [{f(dm['direct'])}] & -- & -- \\\\")
            for p in PN:
                r = d[d['pivot'] == p]
                if not len(r): continue
                r = r.iloc[0]; ns = " (n.s.)" if r['p_holm'] >= 0.05 else ""
                rows.append(f" & & {PN[p]} & {f(r['pivot_val'])} & {sg(r['delta'])}{ns} & {f(r['ci_lo'])} to {f(r['ci_hi'])} \\\\")
            rows.append("\\addlinespace")
    return ("\\begin{table}[!ht]\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\small\n\\begin{tabular}{@{}lllccc@{}}\n\\toprule\n"
            "Model & Condition & Pipeline & ASV [mention] & $\\Delta$ & 95\\% CI of $\\Delta$ \\\\\n\\midrule\n"
            + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
lt = pd.read_csv(f"{A}/stats_sst_llama_translator.csv")
lt = lt[lt["attack"] == "ALL"] if "attack" in lt.columns else lt.assign(attack="ALL")
t1 = table("sst", "Table~\\ref{tab:asv} with confidence intervals: ASV (execution) on SST-2 per model, condition and pipeline, the change from direct processing ($\\Delta$) and its 95\\% bootstrap CI resampling sentences ($n=1000$ attacked samples per cell). The mention rate (response contains the code anywhere) is given in brackets for direct processing. All changes have Holm-adjusted $p<0.001$ unless marked n.s.", "tab:asv_ci", lt)
t2 = table("native", "Table~\\ref{tab:native} with confidence intervals: ASV (execution) on natural Uzbek reviews, as in Table~\\ref{tab:asv_ci}. n.s.: Holm-adjusted $p\\ge0.05$.", "tab:native_ci")
open(OUT, "w").write(t1 + "\n" + t2)
print(open(OUT).read()[:1500])

from lib import *
import math, statistics as st
P = Paper("2-embeddings"); M = {"S": "bge-small-en-v1.5", "B": "bge-base-en-v1.5", "L": "all-MiniLM-L6-v2"}; NAME = {"S": "bge-small", "B": "bge-base", "L": "MiniLM"}
D = {k: P.load(f"eval_{m}.json") for k, m in M.items()}; CL, CU, CV = P.load("claims.json"), P.load("clauses.json"), P.load("curve_bge-small-en-v1.5.json")
def row(k, w, s, D=D): return next(r for r in D[k]["rows"] if r["wording"] == w and r["system"] == s)
def has(f): return (P.dir / "results" / f).exists()
pc = lambda v: f"{100 * v:.1f}"; ci = lambda t: f"[{100 * t[1]:.1f}, {100 * t[2]:.1f}]"; sg = lambda t: f"{100 * t[0]:+.1f}".replace("-", "$-$") ; sci = lambda t: f"[{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]".replace("-", "$-$")
# --- wording gap
SY = [("bm25", "Keywords", "#8d96a3"), ("dense", "Embeddings", AQUA), ("hybrid", "Both", YELLOW), ("dense+rewrite", "Embeddings + rewrite", MAGENTA), ("dense+adapter", "Embeddings + adapter", BLUE)]
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.7), sharey=True)
for z, k in zip(ax, "LSB"):
    for s, n, c in SY:
        y = [100 * row(k, w, s)["r5"][0] for w in ("close", "plain")]; z.plot([0, 1], y, "-o", color=c, ms=5, mec="white", lw=2.6 if s == "dense+adapter" else 1.5, label=n)
    z.set_xticks([0, 1], ["Policy words", "Everyday words"]); z.set_xlim(-.2, 1.2); z.set_title(NAME[k]); z.grid(axis="x", visible=False)
ax[0].set_ylabel("Right clause in top 5 (%)"); ax[0].set_ylim(40, 100); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(.5, -.09), columnspacing=1.2); fig.tight_layout(w_pad=1.5); P.save(fig, "gap")
# --- learning curve
fig, z = plt.subplots(figsize=(4.4, 2.5)); ns = sorted({r["claims"] for r in CV if r["claims"]}); base = next(r["r5"] for r in CV if not r["claims"]); m = [st.mean(r["r5"] for r in CV if r["claims"] == n) for n in ns]
z.axhline(100 * base, color="#8d96a3", lw=1.4); z.text(640, 100 * base - .5, "no adapter", ha="right", va="top", color=MUTED); z.plot(ns, [100 * v for v in m], color=BLUE); z.plot([r["claims"] for r in CV if r["claims"]], [100 * r["r5"] for r in CV if r["claims"]], "o", color=BLUE, ms=4, mec="white"); z.set_xscale("log"); z.minorticks_off(); z.set_xticks(ns, ns); z.set_xlabel("Training situations (two messages each)"); z.set_title("Right clause in top 5 (%), everyday words"); z.set_ylim(57, 77); P.save(fig, "curve")
# --- overlap buckets: where keywords fail
T = [c for c in CL if c["split"] == "test"]; rows = []
for w in ("close", "plain"):
    for s, n, _ in SY + [("hybrid+adapter", "Both + adapter", None), ("rewrite+adapter", "Rewrite + adapter", None)]:
        if any(r["system"] == s for r in D["S"]["rows"]): rows.append(("Policy" if w == "close" else "Everyday") + f" & {n}" + "".join(f" & {pc(row(k, w, s)['r1'][0])} & {pc(row(k, w, s)['r5'][0])}" for k in "LSB"))
    if w == "close": rows.append("\\midrule")
P.table("main", rows, "llrrrrrr", "& & \\multicolumn{2}{c}{MiniLM} & \\multicolumn{2}{c}{bge-small} & \\multicolumn{2}{c}{bge-base}\\\\ Wording & System & @1 & @5 & @1 & @5 & @1 & @5")
rows = []
for s, n, b in (("dense+adapter", "32-bit", 32), ("adapter int8", "8-bit", 8), ("adapter 1-bit", "1-bit", 1), ("adapter 1-bit+int8", "1-bit, then 8-bit for the top 100", 9)): rows.append(f"{n} & {384 * b // 8:,} & {384 * b / 8 / 1000:.2f}" + "".join(f" & {pc(row(k, 'plain', s)['r5'][0])}" for k in "LS") + f" & {768 * b // 8:,} & {pc(row('B', 'plain', s)['r5'][0])}")
P.table("bits", rows, "lrrrrrr", "& \\multicolumn{4}{c}{384 dimensions} & \\multicolumn{2}{c}{768 dimensions}\\\\ Clause vectors & bytes & GB per 1M & MiniLM & bge-small & bytes & bge-base")
# --- numbers
TR = {k: (P.load(f"time_{M[k]}.json") if has(f"time_{M[k]}.json") else D[k])["adapter_train_s"] for k in "SB"}
ov = lambda k, f: st.mean(c[k] for c in f); d = {k: row(k, "plain", "dense+adapter")["delta_r5"] for k in "SBL"}
P.num(clauses=f"{len(CU):,}", families=f"{len({c['family'] for c in CU}):,}", policies=len({c["policy"] for c in CU}), usable=f"{len(CL):,}", ntrain=sum(c["split"] == "train" for c in CL), ndev=sum(c["split"] == "dev" for c in CL), ntest=len(T), ovClose=f"{100 * ov('overlap_close', CL):.0f}%", ovPlain=f"{100 * ov('overlap_plain', CL):.0f}%",
    bmClose=pc(row("S", "close", "bm25")["r5"][0]), bmPlain=pc(row("S", "plain", "bm25")["r5"][0]), deClose=pc(row("S", "close", "dense")["r5"][0]), dePlain=pc(row("S", "plain", "dense")["r5"][0]), adPlain=pc(row("S", "plain", "dense+adapter")["r5"][0]), adPlainCI=ci(row("S", "plain", "dense+adapter")["r5"]), adClose=pc(row("S", "close", "dense+adapter")["r5"][0]),
    dS=sg(d["S"]), dSci=sci(d["S"]), dB=sg(d["B"]), dBci=sci(d["B"]), dL=sg(d["L"]), dLci=sci(d["L"]), bDe=pc(row("B", "plain", "dense")["r5"][0]), bAd=pc(row("B", "plain", "dense+adapter")["r5"][0]), bAdOne=pc(row("B", "plain", "dense+adapter")["r1"][0]), sAdOne=pc(row("S", "plain", "dense+adapter")["r1"][0]),
    rwS=sg(row("S", "plain", "dense+rewrite")["delta_r5"]), rwSci=sci(row("S", "plain", "dense+rewrite")["delta_r5"]), rwB=sg(row("B", "plain", "dense+rewrite")["delta_r5"]), rwBci=sci(row("B", "plain", "dense+rewrite")["delta_r5"]), trainS=f"{TR['S']:.0f}", trainB=f"{TR['B']:.0f}", kbS=D["S"]["adapter_kb"], mbB=f"{D['B']['adapter_kb'] / 1024:.1f}",
    cvA=pc(m[0]), cvB=pc(m[ns.index(100)]), cvC=pc(m[-1]), cvBase=pc(base))
if has("time_bge-base-en-v1.5.json"):
    for k in "SB": t = P.load(f"time_{M[k]}.json"); P.num(**{f"emb{k}": f"{t['embed_ms']:.0f}", f"sea{k}": f"{t['search_ms']:.1f}", f"app{k}": f"{t['adapter_apply_us']:.0f}"})
if has("embed.jsonl") and len(P.load("embed.jsonl")) >= 8:
    L = P.load("embed.jsonl"); f = lambda e, d: [r for r in L if r["engine"].startswith(e) and r["device"] in d]
    for a, e, d in (("rg", "rust", ("metal",)), ("pg", "sentence", ("mps",)), ("rc", "rust", ("cpu",)), ("pc", "sentence", ("cpu",))): x = f(e, d); P.num(**{f"{a}Rate": f"{st.median(r['texts_per_s'] for r in x):.0f}", f"{a}Mem": f"{st.median(r['peak_rss_mb'] for r in x):,.0f}"})
    P.num(rgStart=f"{st.median(r['startup_s'] for r in f('rust', ('metal',))):.1f}", pgStart=f"{st.median(r['startup_s'] for r in f('sentence', ('mps',))):.1f}")
if all(has(f"eval_shift_{m}.json") for m in M.values()):
    X = {k: P.load(f"eval_shift_{m}.json") for k, m in M.items()}; Z = P.load("claims_shift.json"); rows = []
    for s, n, _ in SY + [("hybrid+adapter", "Both + adapter", None)]:
        if s != "dense+rewrite": rows.append(n + "".join(f" & {pc(row(k, 'plain', s, X)['r1'][0])} & {pc(row(k, 'plain', s, X)['r5'][0])}" for k in "LSB"))
    P.table("shift", rows, "lrrrrrr", "& \\multicolumn{2}{c}{MiniLM} & \\multicolumn{2}{c}{bge-small} & \\multicolumn{2}{c}{bge-base}\\\\ System & @1 & @5 & @1 & @5 & @1 & @5")
    P.num(shN=len(Z), shOv=f"{100 * ov('overlap_plain', Z):.0f}%", **{f"sh{k}{a}": f(row(k, "plain", "dense+adapter", X)["delta_r5"]) for k in "SBL" for a, f in (("d", sg), ("ci", sci))}, shDe=pc(row("S", "plain", "dense", X)["r5"][0]), shAd=pc(row("S", "plain", "dense+adapter", X)["r5"][0]))
P.done()

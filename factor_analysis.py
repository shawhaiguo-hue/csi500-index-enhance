# -*- coding: utf-8 -*-
"""因子层：三道门筛选候选 + 中性化效果 + 决定层（产品口径）+ 稳健性。

这个项目最容易犯的错误是 **factor shopping**（试到哪个因子好看就用哪个）。
所以因子集的选择分成两层，职责分开：

    第一层 · 召回层（三道门）：从 6 个候选里筛出值得进入决定层的因子。
    门 1 单因子有效性、门 2 不冗余、门 3 在控制已入选因子后的增量性。
    它只回答「这个因子有没有信号」，不回答「该不该放进产品」。

    第二层 · 决定层（产品目标函数）：只读**全样本因子信息**与结构性约束：
      (a) 必需因子 = 控制其余全部候选 + MV 后边际 |t| ≥ 2 的因子；
      (b) 第二因子 = 与之配对后容量损耗最小、且与之跨簇的因子；
      (c) 第三因子及以后默认不做——除非它在 (a) 中已是必需因子。

    这一层**不能**是「训练期组合 IR 的 argmax」：训练期只有 36 个月，
    候选池全部非空子集的两两配对 |t| ≤ 1.67，全部不显著；argmax 是在
    噪声上取最大，必然收敛到单因子（本数据下收敛到 Liquidity，与决定层
    给出的 BP+LowVol 相反）。组合层绩效仍全部披露
    （factor_subset_search.csv），但**只作披露，不参与选择**。

另两组证据：
    - **中性化效果**：同一因子在「中性化前 / 行业+市值中性化后」的 IC 与多空对比。
    - **稳健性**：参数网格（持股数 × 调仓频率）与子样本。

所有结果落盘到 output/，由 run_all.py 调用，可从头复现。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from config import CFG, ROOT, OUTPUT_DIR                          # noqa: E402
sys.path.insert(0, str(ROOT))

from utils.FactorTest import factor_test                          # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 全部候选与对照
ALL_FACTORS = ["BP", "ROE", "Growth", "Reversal", "Liquidity", "LowVol",
               "MV", "Momentum", "Accrual", "AssetTurn", "GrossProf",
               "ROEStab", "DebtRatio"]
CANDIDATES = ["BP", "ROE", "Growth", "Reversal", "Liquidity", "LowVol",
              "Accrual", "AssetTurn", "GrossProf", "ROEStab"]
CONTROLS = ["BP", "MV"]          # 旧口径的默认控制集，保留给 marginal_t 调用

# 三道门（**候选层**，不是最终选择）—— 2026-11 扩库后重新登记：
#   门1 单因子有效性：Rank IC 的 t 值 ≥ 2
#   门2 独立性：与**已进入候选**的因子截面相关 < 0.5
#   门3 增量性：控制**其余全部候选 + MV**（固定控制集，与检验顺序无关）后，
#       横截面回归的边际 |t| ≥ 2，**且**在 10 个候选上做 Benjamini–Hochberg
#       FDR 校正后 q ≤ 0.10
# 为什么改：原来的门3是「已进入候选 + MV」的前向逐步控制，控制谁取决于
# 排序（排序又取决于数据），因子越多越偏袒先看的那个。固定控制集 + FDR
# 把「多重检验」和「控制集随数据漂移」两个问题一次性处理掉；代价是门槛
# 更严、通过的因子更少——这是**预先登记**的规则，结果不好也不回头改。
# 候选规则：**(门1 或 门3) 且 门2**；最终因子集由 factor_decision 给出。
GATE_IC_T, GATE_CORR, GATE_T = 2.0, 0.5, 2.0
FDR_Q = 0.10
TRAIN_END = 2022                  # 训练期截止年（含）

# 容量损耗的**参考 λ**（固定值，不随产品最终选定的 λ 变动）。
# 为什么必须固定：容量损耗 = AUM=0 与 AUM=10 亿两个解的超额之差，而解的
# 激进程度由 λ 决定。若拿「产品最终选定的 λ」去算容量，而产品 λ 又是先由
# 因子集选出、再反过来用容量挑因子，就成了循环论证（λ 依赖因子集、因子集
# 依赖 λ），结论会随迭代抖动。故按「先定因子集、后定 λ」的顺序，把一个
# 参考 λ 固定下来算容量，再独立地选产品 λ。取 3（本项目历次分析沿用的
# a priori 值）；不同参考 λ 下的稳健性在 README 中披露。
REF_LAMBDA_CAP = 3.0


# --------------------------------------------------------------------------- #
# 复用：单因子统计
# --------------------------------------------------------------------------- #
def _ic_stats(result: dict, dates: pd.DatetimeIndex, name: str) -> dict:
    """从 factor_test 结果提取 Rank IC / ICIR / 多空 / 置信区间。"""
    rank_ic = pd.Series(result["Rank_IC"][1:], index=dates[1:]).dropna()
    icir = rank_ic.mean() / rank_ic.std(ddof=1) if rank_ic.std(ddof=1) else np.nan
    group_returns = pd.DataFrame(result["GroupRtn"][1:], index=dates[1:])
    long_short = group_returns.iloc[:, -1] - group_returns.iloc[:, 0]
    n = len(rank_ic)
    se = rank_ic.std(ddof=1) / np.sqrt(n) if n else np.nan
    return {"因子": name, "Rank IC": rank_ic.mean(), "ICIR": icir,
            "IC t值": rank_ic.mean() / se if se else np.nan,
            "IC 标准误": se, "IC 95%CI下": rank_ic.mean() - 1.96 * se,
            "IC 95%CI上": rank_ic.mean() + 1.96 * se, "期数": n,
            "多空月均": long_short.mean(),
            "多空期末净值": (1 + long_short).prod()}


def factor_corr(prep: dict, names=None) -> pd.DataFrame:
    """因子两两截面相关的月度均值。"""
    f = prep["factors"]
    names = names or ALL_FACTORS
    mat = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            mat.loc[a, b] = f[a].corrwith(f[b], axis=1).mean()
    mat.to_csv(OUTPUT_DIR / "factor_corr.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(mat.values.astype(float), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{mat.values[i, j]:.2f}", ha="center", va="center",
                    color="black", fontsize=8)
    ax.set_title("因子截面相关（月度均值，已中性化）")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "factor_corr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return mat


def factor_vif(prep: dict, names=None) -> pd.DataFrame:
    """逐月把每个因子对其它因子做截面回归，VIF = 1/(1-R²)，取时间均值。"""
    f = prep["factors"]
    names = names or ALL_FACTORS
    rows = []
    for target in names:
        others = [k for k in names if k != target]
        vifs = []
        for d in f[target].index:
            y = f[target].loc[d]
            X = pd.concat([f[k].loc[d] for k in others], axis=1)
            X.columns = others
            df = pd.concat([X, y.rename("y")], axis=1).dropna()
            if len(df) < 30:
                continue
            A = np.column_stack([np.ones(len(df)), df[others].values])
            beta, *_ = np.linalg.lstsq(A, df["y"].values, rcond=None)
            resid = df["y"].values - A @ beta
            r2 = 1 - resid.var() / df["y"].values.var()
            vifs.append(1 / (1 - r2) if r2 < 1 else np.inf)
        rows.append({"因子": target, "VIF均值": np.mean(vifs),
                     "VIF中位": np.median(vifs)})
    vif = pd.DataFrame(rows)
    vif.to_csv(OUTPUT_DIR / "factor_vif.csv", index=False, encoding="utf-8-sig")
    return vif


def marginal_t(prep: dict, name: str, controls=CONTROLS) -> float:
    """控制 BP/MV 后，因子 name 在横截面回归中的边际 t 值。"""
    f, ret, dates = prep["factors"], prep["returns"], prep["dates"]
    cols = controls + [name]
    coefs = []
    for i in range(len(dates) - 1):
        X = pd.concat([f[k].iloc[i] for k in cols], axis=1)
        X.columns = cols
        df = pd.concat([X, ret.iloc[i + 1].rename("y")], axis=1).dropna()
        if len(df) < 30:
            continue
        A = np.column_stack([np.ones(len(df)), df[cols].values])
        beta, *_ = np.linalg.lstsq(A, df["y"].values, rcond=None)
        coefs.append(beta[-1])
    coefs = np.array(coefs)
    if len(coefs) < 3 or not coefs.std(ddof=1):
        return np.nan
    return coefs.mean() / (coefs.std(ddof=1) / np.sqrt(len(coefs)))


# --------------------------------------------------------------------------- #
# A. 三道门槛筛选
# --------------------------------------------------------------------------- #
def _window_prep(prep: dict, start=None, end=None) -> dict:
    """把 prep 截到给定区间（分窗口跑门 / 组合层时复用）。"""
    if start is None and end is None:
        return prep
    lo = pd.Timestamp(start) if start is not None else prep["dates"][0]
    hi = pd.Timestamp(end) if end is not None else prep["dates"][-1]
    mask = (prep["dates"] >= lo) & (prep["dates"] <= hi)
    sub = dict(prep)
    sub["dates"] = prep["dates"][mask]
    sub["factors"] = {k: v.reindex(sub["dates"])
                      for k, v in prep["factors"].items()}
    sub["returns"] = prep["returns"].reindex(sub["dates"])
    return sub


def three_gate_screen(prep: dict, out_name: str = "factor_screen.csv",
                      label: str = "全样本", save: bool = True) -> pd.DataFrame:
    """候选层：逐因子过三道门，输出「候选 / 剔除」与理由。

    候选规则 **(门1 或 门3) 且 门2**，按 |ICIR| 从强到弱逐个判断。
    门 3 的控制集是**其余全部候选 + MV**（固定，与顺序无关），再做
    Benjamini–Hochberg FDR 校正（10 个候选，q=0.10）；门 2 只与已进入
    候选的因子比较，避免冗余因子扎堆。

    注意：这里的「候选」**不是最终因子集**。最终集合由 factor_decision 的
    决定层给出；门只看单因子/横截面信号，看不到容量约束与产品的跨簇要求。
    """
    f, returns, dates = prep["factors"], prep["returns"], prep["dates"]

    stats_tbl = {}
    for name in CANDIDATES:
        res = factor_test(f[name], returns, NumOfGroup=5, DispFlag=False,
                          PlotFlag=False, comsn=0)
        stats_tbl[name] = _ic_stats(res, dates, name)

    corr = pd.DataFrame(index=CANDIDATES, columns=CANDIDATES, dtype=float)
    for a in CANDIDATES:
        for b in CANDIDATES:
            corr.loc[a, b] = f[a].corrwith(f[b], axis=1).mean()

    # 门 1：单因子 Rank IC 的 t 值
    gate1 = {k: bool(abs(v["IC t值"]) >= GATE_IC_T)
             for k, v in stats_tbl.items()}

    # 门 3 的边际 t：控制**其余全部候选 + MV**，与检验顺序无关
    mt, controls_used = {}, {}
    for k in CANDIDATES:
        controls = [x for x in CANDIDATES if x != k] + ["MV"]
        controls_used[k] = "+".join(controls)
        mt[k] = marginal_t(prep, k, controls=controls)

    # Benjamini–Hochberg：在全部候选上控制错误发现率（q=0.10）
    pk = [k for k in CANDIDATES if np.isfinite(mt[k])]
    pvals = np.array([2 * stats.norm.sf(abs(mt[k])) for k in pk])
    qvals_arr = np.ones(len(pk))
    if len(pk):
        order_p = np.argsort(pvals)
        n_p = len(pk)
        prev = 1.0
        for rank in range(n_p, 0, -1):
            i = order_p[rank - 1]
            prev = min(prev, pvals[i] * n_p / rank)
            qvals_arr[i] = prev
    qvals = dict(zip(pk, qvals_arr))

    order = sorted(CANDIDATES, key=lambda k: -abs(stats_tbl[k]["ICIR"]))
    kept, gate2, gate3 = [], {}, {}
    corr_with, verdict, why = {}, {}, {}
    for k in order:
        # 门 2：与已进入候选的因子比较（第一个因子无对照）
        worst, who = 0.0, ""
        for j in kept:
            c = abs(corr.loc[k, j])
            if c > worst:
                worst, who = c, j
        corr_with[k] = worst
        gate2[k] = worst < GATE_CORR
        # 门 3：|边际 t| ≥ 2 且 FDR q ≤ 0.10
        gate3[k] = bool(np.isfinite(mt[k]) and abs(mt[k]) >= GATE_T
                        and qvals.get(k, 1.0) <= FDR_Q)
        useful = gate1[k] or gate3[k]
        ok = useful and gate2[k]
        verdict[k] = ok
        reasons = []
        if not gate2[k]:
            reasons.append(f"与{who}相关{worst:.2f}≥{GATE_CORR}")
        if not useful:
            reasons.append(f"IC t={stats_tbl[k]['IC t值']:.2f}、"
                           f"边际t={mt[k]:.2f}（q={qvals.get(k, np.nan):.2f}）"
                           f" 均不显著")
        if ok:
            reasons.append("单因子显著" if gate1[k] else "仅条件显著")
        why[k] = "；".join(reasons)
        if ok:
            kept.append(k)

    rows = []
    for k in CANDIDATES:
        s = stats_tbl[k]
        rows.append({
            "区间": label,
            "因子": k, "Rank IC": s["Rank IC"], "ICIR": s["ICIR"],
            "IC t值": s["IC t值"],
            "IC 95%CI下": s["IC 95%CI下"], "IC 95%CI上": s["IC 95%CI上"],
            "期数": s["期数"], "多空月均": s["多空月均"],
            "多空净值": s["多空期末净值"],
            f"门1 IC|t|≥{GATE_IC_T:.0f}": "✓" if gate1[k] else "✗",
            "最大相关": corr_with[k],
            f"门2 相关<{GATE_CORR}": "✓" if gate2[k] else "✗",
            "控制集": controls_used[k],
            "边际t值": mt[k],
            "边际p值": (2 * stats.norm.sf(abs(mt[k]))
                        if np.isfinite(mt[k]) else np.nan),
            "BH q值": qvals.get(k, np.nan),
            f"门3 |t|≥{GATE_T:.0f}且FDR q≤{FDR_Q:.2f}": (
                "✓" if gate3[k] else "✗")
            if np.isfinite(mt[k]) else "—",
            "结论": "候选" if verdict[k] else "剔除",
            "理由": why[k],
        })
    tbl = pd.DataFrame(rows)
    if save:
        tbl.to_csv(OUTPUT_DIR / out_name, index=False, encoding="utf-8-sig")
    if save and out_name == "factor_screen.csv":
        corr.to_csv(OUTPUT_DIR / "factor_corr_candidates.csv",
                    encoding="utf-8-sig")
    return tbl


def candidate_pool(prep: dict, cfg=CFG) -> dict:
    """三道门在**全样本 / 训练 / 测试**三个窗口各跑一次，汇总候选池。

    候选池取全样本结论——这一层是**召回导向**的预筛：宁可多放一个因子，
    让决定层去否决它；反过来（用 36 个月的门去卡因子）会把训练期 t=0.49
    的 BP 直接排除，而 BP 在产品口径下的价值并不由训练期单因子 t 决定。
    训练/测试窗口的结论作为**披露列**保留，用来说明候选对区间的依赖。
    """
    spans = [("全样本", None, None),
             ("训练 2020–2022", "2020-01-01", "2022-12-31"),
             ("测试 2023–2025", "2023-01-01", "2025-12-31")]
    tbls = {}
    for label, lo, hi in spans:
        sub = _window_prep(prep, lo, hi)
        fn = ("factor_screen.csv" if label == "全样本"
              else f"factor_screen_{label}.csv")
        tbls[label] = three_gate_screen(sub, out_name=fn, label=label)

    base = tbls["全样本"].set_index("因子")
    out = base[["Rank IC", "ICIR", "IC t值", "IC 95%CI下", "IC 95%CI上",
                "期数", "结论"]].rename(columns={"结论": "全样本 结论"}).copy()
    for label, _, _ in spans[1:]:
        t = tbls[label].set_index("因子")
        out[f"{label} 结论"] = t["结论"]
        out[f"{label} IC t"] = t["IC t值"]
        out[f"{label} 边际t"] = t["边际t值"]
    out["候选池"] = (out["全样本 结论"] == "候选")
    out = out.reset_index()
    out.to_csv(OUTPUT_DIR / "factor_candidates.csv", index=False,
               encoding="utf-8-sig")
    return {"table": out, "pool": out.loc[out["候选池"], "因子"].tolist(),
            "windows": tbls}


def _excess_by_year(ex: pd.Series, years) -> dict[int, float]:
    """把一个（超额）收益序列按自然年逐年折算成年化值（月均 × 12）。"""
    out = {}
    for y in years:
        s = ex[ex.index.year == y].dropna()
        out[y] = float(s.mean() * 12) if len(s) >= 6 else np.nan
    return out


def _paired_t(a: pd.Series, b: pd.Series, mask: pd.Series) -> float:
    """两个组合逐月超额之差 a−b 的 t 值（仅取 mask 内的月份）。"""
    d = (a - b)[mask].dropna()
    if len(d) < 3 or not d.std(ddof=1):
        return np.nan
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))


def _disclosure_paths(recs: dict, excess: dict, pool: list[str],
                      te_band=(0.03, 0.08),
                      t_gate: float = GATE_T) -> dict:
    """**已废弃的选择规则**，只保留为披露列，不参与任何决定。

    原规则：在训练期上按「训练期组合 IR 最大」起步，做后向剔除 / 前向贪心，
    新增因子需让训练期超额提升的配对 t ≥ 2。它的问题不是实现 bug，而是统计
    事实：训练期只有 36 个月，候选池全部非空子集两两配对 |t| ≤ 1.67，全部
    不显著；argmax 训练期 IR 是在噪声上取最大，两条标准步进都停在 Liquidity
    单因子——与决定层给出的 BP+LowVol 相反。

    保留这个函数是为了**如实披露**被否决的规则会给出什么答案，而不是
    偷偷删掉它。它的输出只进 factor_subset_search.csv 的「披露:」列。
    """
    train_mask = pd.Series(
        [i.year <= TRAIN_END for i in next(iter(excess.values())).index],
        index=next(iter(excess.values())).index)

    def t_ir(key: frozenset) -> float:
        ex = excess[key][train_mask].dropna()
        return float(ex.mean() / ex.std(ddof=1) * np.sqrt(12))

    def t_te(key: frozenset) -> float:
        return float(recs[key]["train_跟踪误差"])

    def in_band(key: frozenset) -> bool:
        return te_band[0] <= t_te(key) <= te_band[1]

    # ---- 1. 起点：带内训练 IR 最高 ----
    valid = [k for k in recs if in_band(k)] or list(recs)
    current = max(valid, key=t_ir)

    # ---- 2. 后向剔除 ----
    path, drop_t = [current], {}
    while len(current) > 1:
        cands = []
        for f in sorted(current):
            reduced = current - {f}
            if reduced not in recs:          # 池子大时未枚举的组合（见 subset_search）
                continue
            if not in_band(reduced):
                continue
            t = _paired_t(excess[current], excess[reduced], train_mask)
            if np.isfinite(t) and t < t_gate:
                cands.append((t, reduced))
        if not cands:
            break
        t_drop, reduced = min(cands, key=lambda z: z[0])
        drop_t[reduced] = t_drop
        current = reduced
        path.append(current)
    backward = current

    # ---- 3. 前向贪心（敏感性检验） ----
    singles = [frozenset([x]) for x in pool]
    start = max([s for s in singles if in_band(s)] or singles, key=t_ir)
    fwd, fwd_t = [start], {}
    while len(fwd[-1]) < len(pool):
        best = None
        for f in pool:
            if f in fwd[-1]:
                continue
            cand = fwd[-1] | {f}
            if cand not in recs:             # 同上：未枚举的组合直接跳过
                continue
            t = _paired_t(excess[cand], excess[fwd[-1]], train_mask)
            if np.isfinite(t) and t >= t_gate and in_band(cand):
                if best is None or t_ir(cand) > t_ir(best[0]):
                    best = (cand, t)
        if best is None:
            break
        fwd_t[best[0]] = best[1]
        fwd.append(best[0])
    forward = fwd[-1]

    return {"selected": sorted(backward), "path": path,
            "drop_t": drop_t, "forward_selected": sorted(forward),
            "forward_path": fwd, "forward_t": fwd_t,
            "start": path[0]}


def _pairwise_corr(prep: dict, names: list[str]) -> pd.DataFrame:
    """候选因子两两截面相关的月度均值。"""
    f = prep["factors"]
    mat = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            mat.loc[a, b] = f[a].corrwith(f[b], axis=1).mean()
    return mat


def _capacity_by_subset(prep: dict, items, cfg=CFG,
                        lam: float | None = None) -> dict:
    """同一分数、同一优化器，只关/开逐股流动性上限：年化超额差 = 容量损耗。

    AUM=0 关闭 `w_i ≤ 参与率·ADV_i/AUM` 这一逐股上限，等于「钱多到不用
    考虑容量」；AUM=目标规模时才是产品真实约束。两者之差衡量这组因子
    在高分小票上的集中程度——集中度越高，容量损耗越大。它不是样本内
    绩效比较，而是**结构性约束的代价**。
    """
    from dataclasses import replace
    from optimizer import optimized_weights, portfolio_from_weights
    from backtest import (rank_composite, benchmark_returns,
                          performance_metrics)

    lam = REF_LAMBDA_CAP if lam is None else lam
    items = list(items)
    score = rank_composite(prep["factors"], items, [1] * len(items))
    bench = benchmark_returns(prep["dates"], cfg)["bench"]
    ex = {}
    for aum in (0.0, cfg.opt_aum_target):
        c = replace(cfg, opt_aum_target=aum)
        w = optimized_weights(score, prep, lam, c)
        r = pd.Series(portfolio_from_weights(w, prep, c)["ret"],
                      index=prep["dates"])
        ex[aum] = float(performance_metrics(r, bench)["年化超额"])
    return {"无约束超额": ex[0.0], "目标规模超额": ex[cfg.opt_aum_target],
            "容量损耗": ex[0.0] - ex[cfg.opt_aum_target]}


def factor_decision(prep: dict, pool: list[str], cfg=CFG,
                    lam: float | None = None,
                    capacity: dict | None = None) -> dict:
    """决定层：把召回层的候选池变成最终因子集（产品口径）。

    规则**先定后测**，只用全样本因子信息与结构性约束，不看任何组合期
    绩效（训练期、测试期都不看）：

      1. **必需因子**：候选池内控制其余全部候选 + MV 后 |边际 t| ≥ 2 者。
         全样本横截面回归 = 72 个月 × 每月数百只股票，统计效力远高于
         36 个月的组合 IR；它回答「这个因子有没有独立信息」。
      2. **第二因子**：其余候选里选**与必需因子配对后容量损耗最小**者；
         若容量损耗相差 < 0.10pp，取与必需因子截面相关更低（更跨簇）者。
         容量损耗是产品约束（10 亿规模下逐股权重上限的代价），不是统计量。
         容量按**固定参考 λ=REF_LAMBDA_CAP** 计算，不看产品最终选的 λ，
         否则「λ 依赖因子集、因子集依赖 λ」构成循环。
      3. **第三因子及以后不做**：候选池里没有第二个通过 (1) 的因子。训练期
         两两差异全部不显著，加第三个只增加估计误差。
      4. **兜底（预先写定，非临时发挥）**：若候选池内**无人**达到 |t| ≥ 2，
         不存在「必需因子」，则取边际 |t| 最强的那个作为锚，再按第 2 步选第二
         因子，并在输出里显式标注「兜底」。这条兜底规则是先写进代码的，不是
         看到结果后补的；它保证规则在「没有显著因子」时仍有确定的输出，避免
         事后挑因子。

    必须如实说明：第 2 步**不是统计结论**，而是产品判断（容量互补 + 跨簇
    分散），输出里逐条给出容量损耗与相关系数供核对，不伪装成统计推断。
    """
    pool = list(pool)
    lam = REF_LAMBDA_CAP if lam is None else lam
    mt = {k: marginal_t(prep, k,
                        controls=[x for x in pool if x != k] + ["MV"])
          for k in pool}
    corr = _pairwise_corr(prep, pool)
    capacity = dict(capacity or {})

    def cap(items) -> float:
        """配对/单因子容量损耗，单位 **pp**（与阈值 0.10pp 同口径）。"""
        key = frozenset(items)
        if key not in capacity:
            capacity[key] = _capacity_by_subset(prep, sorted(key), cfg, lam)
        return float(capacity[key]["容量损耗"]) * 100.0

    required = [k for k in pool
                if np.isfinite(mt[k]) and abs(mt[k]) >= GATE_T]
    fallback = not required
    if fallback:                        # 兜底：至少留边际最强的那个
        required = [max(pool, key=lambda k: abs(mt[k]))]
    req = required[0]

    second = None
    pair_tbl = {}
    if len(required) < 2:
        for k in pool:
            if k in required:
                continue
            pair_tbl[k] = {"与必需因子相关": float(corr.loc[req, k]),
                           "配对容量损耗": cap([req, k])}
        if pair_tbl:
            best = min(v["配对容量损耗"] for v in pair_tbl.values())
            near = [k for k, v in pair_tbl.items()
                    if v["配对容量损耗"] - best <= 0.10]
            # 容量损耗接近时，取与必需因子相关性更低（更跨簇）的那个
            second = min(near, key=lambda k:
                         abs(pair_tbl[k]["与必需因子相关"]))
            required = required + [second]

    selected = sorted(required)
    rows = []
    for k in pool:
        ok = k in required
        if ok and k == req and fallback:
            why = (f"**兜底**：候选池内没有 |t| ≥ {GATE_T:.0f} 的因子，"
                   f"取边际最强的一个（|t|={abs(mt[k]):.2f}）")
        elif ok and k == req:
            why = (f"控制其余候选后 |t|={abs(mt[k]):.2f} ≥ {GATE_T:.0f}，"
                   f"独立信息显著")
        elif ok:
            why = (f"配对容量损耗 {pair_tbl[k]['配对容量损耗']:.2f}pp 最低，"
                   f"与{req}相关 {pair_tbl[k]['与必需因子相关']:+.2f}（跨簇）")
        elif pair_tbl:
            why = (f"配对容量损耗 {pair_tbl[k]['配对容量损耗']:.2f}pp，"
                   f"高于入选者；与{req}相关 "
                   f"{pair_tbl[k]['与必需因子相关']:+.2f}；"
                   f"控制其余候选后 |t|={abs(mt[k]):.2f}")
        else:
            why = f"控制其余候选后 |t|={abs(mt[k]):.2f} 不足"
        rows.append({
            "因子": k,
            "控制其余候选边际t": mt[k],
            "与必需因子相关": (float(corr.loc[req, k])
                         if req is not None else np.nan),
            "单因子容量损耗(pp)": cap([k]) if len(pool) > 1 else 0.0,
            "配对容量损耗(pp)": (pair_tbl[k]["配对容量损耗"]
                            if k in pair_tbl else np.nan),
            "结论": "入选" if ok else "排除",
            "理由": why,
        })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "factor_decision.csv", index=False,
               encoding="utf-8-sig")
    return {"selected": selected, "required": [req], "fallback": fallback,
            "second": second,
            "marginal_t": mt, "corr": corr, "pairs": pair_tbl,
            "capacity": capacity, "table": tbl}


def subset_search(prep: dict, pool: list[str], cfg=CFG,
                  lam: float | None = None) -> dict:
    """**披露**：枚举候选池的全部非空子集，把绩效与容量损耗摊开。

    这里**不做选择**——最终因子集见 `factor_decision`。保留这张表是为了
    让读者看到：(a) 同一组因子在训练/测试期的表现差异有多大；(b) 曾用过
    的「训练期组合 IR 的 argmax」规则会给出什么答案（「披露:」列）。求解在
    全样本上逐期进行（因果的，训练期数字与只看训练期完全一致）。

    每个子集额外解一次 AUM=0 的版本，两者年化超额之差即「容量损耗」，
    供决定层衡量因子配对的容量互补性，同时作为披露列输出。
    """
    from dataclasses import replace
    from itertools import combinations
    from optimizer import optimized_weights, portfolio_from_weights
    from backtest import (rank_composite, benchmark_returns,
                          performance_metrics)

    lam = REF_LAMBDA_CAP if lam is None else lam
    bench = benchmark_returns(prep["dates"], cfg)["bench"]
    cfg0 = replace(cfg, opt_aum_target=0.0)
    years = list(range(2020, 2026))
    recs, excess, capacity = {}, {}, {}

    # 枚举上限：每个子集要解 2 次 QP（有/无 AUM 约束，各约 20 s），
    # 子集数随池子指数增长（5 个 31 组≈21 分钟、6 个 63 组≈46 分钟）。
    # 决定层最多选 2 个因子，故池子 >4 时只枚举 ≤2 因子子集 + 全池，
    # 披露覆盖面不减（单因子、两两配对、全池都在），只是省掉用不上的
    # 3~n−1 元组合。**这不是选择规则的一部分**，表本身不参与决策。
    max_k = len(pool) if len(pool) <= 4 else 2
    subsets = [list(c) for k in range(1, max_k + 1)
               for c in combinations(pool, k)]
    if len(pool) > 4:
        subsets.append(list(pool))

    for items in subsets:
        k = len(items)
        key = frozenset(items)
        score = rank_composite(prep["factors"], items, [1] * k)
        w = optimized_weights(score, prep, lam, cfg)
        res = portfolio_from_weights(w, prep, cfg)
        r = pd.Series(res["ret"], index=prep["dates"])
        ex = (r - bench.reindex(r.index)).dropna()
        excess[key] = ex
        tr = r.index.year <= TRAIN_END
        te = r.index.year > TRAIN_END
        m_all = performance_metrics(r, bench)
        m_tr = performance_metrics(r[tr], bench)
        m_te = performance_metrics(r[te], bench)
        # 容量损耗：同一分数、同一优化器，只关掉逐股流动性上限
        w0 = optimized_weights(score, prep, lam, cfg0)
        r0 = pd.Series(portfolio_from_weights(w0, prep, cfg0)["ret"],
                       index=prep["dates"])
        m0 = performance_metrics(r0, bench)
        capacity[key] = {"无约束超额": m0["年化超额"],
                         "目标规模超额": m_all["年化超额"],
                         "容量损耗": m0["年化超额"] - m_all["年化超额"]}
        rec = {
            "因子组合": " + ".join(items), "因子数": k,
            "train_超额": m_tr["年化超额"],
            "train_跟踪误差": m_tr["跟踪误差"],
            "train_信息比率": m_tr["信息比率"],
            "train_超额最大回撤": m_tr["超额最大回撤"],
            "test_超额": m_te["年化超额"],
            "test_跟踪误差": m_te["跟踪误差"],
            "test_信息比率": m_te["信息比率"],
            "全样本_超额": m_all["年化超额"],
            "全样本_信息比率": m_all["信息比率"],
            "容量损耗(pp)": (m0["年化超额"] - m_all["年化超额"]) * 100,
        }
        yex = _excess_by_year(ex, years)
        for y in years:
            rec[f"{y}年超额"] = yex[y]
        rec["train_正年数"] = int(sum(yex[y] > 0 for y in years
                                      if y <= TRAIN_END))
        recs[key] = rec

    # 被否决规则的输出：仅作披露，不参与决定
    old = _disclosure_paths(recs, excess, pool)
    excess_df = pd.concat(excess, axis=1)
    excess_df.columns = [" + ".join(sorted(k)) for k in excess_df.columns]
    excess_df.to_csv(OUTPUT_DIR / "factor_subset_excess.csv",
                     encoding="utf-8-sig")

    rows = []
    for key, rec in recs.items():
        rows.append({
            **rec,
            "披露:后向剔除t": old["drop_t"].get(key, np.nan),
            "披露:前向入选t": old["forward_t"].get(key, np.nan),
        })
    tbl = (pd.DataFrame(rows)
           .sort_values(["因子数", "train_信息比率"], ascending=[True, False])
           .reset_index(drop=True))

    def _label(p):
        return " + ".join(sorted(p))

    return {"table": tbl, "capacity": capacity, "pool": list(pool),
            "old_selected": old["selected"],
            "old_path": [_label(p) for p in old["path"]],
            "old_forward": old["forward_selected"],
            "old_forward_path": [_label(p) for p in old["forward_path"]]}


def annotate_selected(tbl: pd.DataFrame, selected) -> pd.DataFrame:
    """给披露表打「选中」标记并落盘（决定层给出结论之后调用）。"""
    key = frozenset(selected)
    out = tbl.copy()
    out["选中"] = [frozenset(str(s).split(" + ")) == key
                 for s in out["因子组合"]]
    out.to_csv(OUTPUT_DIR / "factor_subset_search.csv", index=False,
               encoding="utf-8-sig")
    return out



# --------------------------------------------------------------------------- #
# B. 中性化效果
# --------------------------------------------------------------------------- #
def neutralization_effect(prep: dict) -> pd.DataFrame:
    """同一因子的「中性化前 vs 行业+市值中性化后」IC 与多空对比。"""
    raw, neutral, returns, dates = (prep["raw_monthly"], prep["factors"],
                                    prep["returns"], prep["dates"])
    rows = []
    for name in CANDIDATES:
        r = factor_test(raw[name], returns, NumOfGroup=5, DispFlag=False,
                        PlotFlag=False, comsn=0)
        n = factor_test(neutral[name], returns, NumOfGroup=5, DispFlag=False,
                        PlotFlag=False, comsn=0)
        sr, sn = _ic_stats(r, dates, name), _ic_stats(n, dates, name)
        rows.append({
            "因子": name,
            "中性化前 IC": sr["Rank IC"], "中性化前 ICIR": sr["ICIR"],
            "中性化后 IC": sn["Rank IC"], "中性化后 ICIR": sn["ICIR"],
            "IC 变化": sn["Rank IC"] - sr["Rank IC"],
            "ICIR 变化": sn["ICIR"] - sr["ICIR"],
            "中性化前多空净值": sr["多空期末净值"],
            "中性化后多空净值": sn["多空期末净值"],
        })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "neutralization_effect.csv", index=False,
               encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(tbl))
    ax.bar(x - 0.2, tbl["中性化前 ICIR"], 0.4, label="中性化前", color="#95a5a6")
    ax.bar(x + 0.2, tbl["中性化后 ICIR"], 0.4, label="行业+市值中性化后",
           color="#c0392b")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(tbl["因子"], rotation=0)
    ax.set_ylabel("ICIR")
    ax.set_title("中性化前后的 ICIR 对比")
    ax.legend(fontsize=8)
    ax.grid(axis="y", ls=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "neutralization_effect.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    return tbl


# --------------------------------------------------------------------------- #
# B2. 组合层取舍：单因子 / 双因子 / 三因子 并列（等权构造，描述性）
# --------------------------------------------------------------------------- #
def composite_sensitivity(prep: dict, cfg=CFG) -> pd.DataFrame:
    """等权构造下把因子组合全部并列——**描述性**，不参与选因子。

    在两层筛选（A 门 = 召回层、A3 决定层 = 产品口径）里，这张表的作用是
    让读者看到结论对「挑哪一组组合」有多敏感：同一个因子在不同构造下
    的边际价值会变号（如 Liquidity 在等权 top-250 下排倒数第二，在跟踪
    优化构造下训练期 IR 排第二）。正因为如此，最终因子集不能由某个
    构造下的组合绩效来定，而要回到因子信息与产品约束。**描述性，不参与
    选择。**
    """
    from backtest import (rank_composite, portfolio_backtest,
                          performance_metrics, benchmark_returns)
    f, returns, dates = prep["factors"], prep["returns"], prep["dates"]
    bench = benchmark_returns(dates, cfg)["bench"]

    combos = [["BP"], ["Liquidity"], ["Growth"], ["LowVol"], ["Reversal"],
              ["ROE"], ["Accrual"], ["AssetTurn"], ["ROEStab"],
              ["BP", "Liquidity"], ["BP", "Growth"], ["BP", "Accrual"],
              ["Liquidity", "Growth"], ["BP", "LowVol"],
              ["BP", "Growth", "Liquidity"],
              ["BP", "Growth", "Liquidity", "LowVol"],
              ["BP", "Growth", "Reversal", "Liquidity"],
              ["BP", "ROE", "Growth", "Reversal", "Liquidity", "LowVol"]]
    rows = []
    for items in combos:
        score = rank_composite(f, items, [1] * len(items))
        res = portfolio_backtest(score, returns, dates, "+".join(items), cfg)
        m = performance_metrics(res["ret"], bench)
        rows.append({
            "因子组合": " + ".join(items), "因子数": len(items),
            "年化超额": m["年化超额"], "信息比率": m["信息比率"],
            "超额最大回撤": m["超额最大回撤"], "跟踪误差": m["跟踪误差"],
            "月度胜率": m["月度胜率"], "夏普比率": m["夏普比率"],
            "月均换手": res["turnover"].iloc[1:].mean(),
        })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "factor_combo.csv", index=False,
               encoding="utf-8-sig")
    return tbl


# --------------------------------------------------------------------------- #
# B3. 优化构造下的因子组合并列（描述性；最终依据见 A3 子集搜索）
# --------------------------------------------------------------------------- #
def combo_under_optimizer(prep: dict, cfg=CFG,
                          pool: list[str] | None = None) -> pd.DataFrame:
    """同一跟踪优化器下，把选中的因子集与候选池里的常见替代组合并列。

    这张表是决定层的**旁证**：决定层给出 cfg.alpha_items；这里把候选池里
    的单因子与两两组合在同一 λ、同一约束下的全样本与样本外数字摊开，便于
    核对「规则选出的组合」不是被挑出来的特例。两者用同一求解器，同一组合
    的数字必然一致。
    """
    from optimizer import optimized_weights, portfolio_from_weights, effective_n
    from backtest import rank_composite, benchmark_returns, performance_metrics

    bench = benchmark_returns(prep["dates"], cfg)["bench"]
    # 第一行必须是选中组合（与 config 一致），其余是候选池里的替代方案。
    sel = list(cfg.alpha_items)
    pool = list(pool or ["BP", "Reversal", "LowVol"])
    combos = [sel]
    alts = [[k] for k in pool]
    alts += [[a, b] for i, a in enumerate(pool) for b in pool[i + 1:]]
    if len(pool) <= 3:
        alts.append(list(pool))
    for c in alts:
        if c != sel and c not in combos:
            combos.append(c)
    rows = []
    for items in combos:
        score = rank_composite(prep["factors"], items, [1] * len(items))
        w = optimized_weights(score, prep, cfg.opt_lambda_te, cfg)
        res = portfolio_from_weights(w, prep, cfg)
        m = performance_metrics(res["ret"], bench)
        r = res["ret"]
        rec = {
            "因子组合": " + ".join(items), "因子数": len(items),
            "年化超额": m["年化超额"], "信息比率": m["信息比率"],
            "跟踪误差": m["跟踪误差"], "超额最大回撤": m["超额最大回撤"],
            "月度胜率": m["月度胜率"],
            "月均换手": float(res["turnover"].iloc[1:].mean()),
            "有效持股数": float(effective_n(w).mean()),
        }
        # 训练/测试期分开报：换因子集如果只看全样本，等于把持有期用掉一半
        # 去做选择；分列出来才能看出「多出来的 alpha 是否在样本外还成立」。
        for label, mask in [("train", r.index.year <= 2022),
                            ("test", r.index.year > 2022)]:
            mm = performance_metrics(r[mask], bench)
            rec[f"{label}_超额"] = mm["年化超额"]
            rec[f"{label}_IR"] = mm["信息比率"]
            rec[f"{label}_超额MDD"] = mm["超额最大回撤"]
        rows.append(rec)
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "factor_combo_optimizer.csv", index=False,
               encoding="utf-8-sig")
    return tbl


# --------------------------------------------------------------------------- #
# D. 样本外：子样本因子稳定性 + 训练/测试绩效
# --------------------------------------------------------------------------- #
def subperiod_stability(prep: dict, cfg=CFG) -> pd.DataFrame:
    """把样本切成 2020–2022 / 2023–2025，各跑一次三道门槛。

    如果某个因子只在一个子样本里显著，说明它的「入选」依赖特定区间，
    必须如实披露——这比全样本一次性检验更能说明策略的可信度。
    """
    spans = [("2020–2022", "2019-12-01", "2022-12-31"),
             ("2023–2025", "2022-12-31", "2025-12-31")]
    rows = []
    for label, start, end in spans:
        mask = ((prep["dates"] >= pd.Timestamp(start))
                & (prep["dates"] <= pd.Timestamp(end)))
        sub_dates = prep["dates"][mask]
        sub = dict(prep)
        sub["dates"] = sub_dates
        sub["factors"] = {k: v.reindex(sub_dates)
                          for k, v in prep["factors"].items()}
        sub["returns"] = prep["returns"].reindex(sub_dates)
        # 分窗口明细不单独落盘：同一信息已在 factor_screen_subperiods.csv
        # 与 candidate_pool 的三窗口披露列里，避免近似重复的结果文件。
        tbl = three_gate_screen(sub, label=label, save=False)
        for _, r in tbl.iterrows():
            rows.append({"区间": label, "因子": r["因子"],
                         "IC t值": r["IC t值"], "ICIR": r["ICIR"],
                         "边际t值": r["边际t值"], "结论": r["结论"]})
    out = pd.DataFrame(rows).pivot(index="因子", columns="区间")
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out = out.reset_index()
    out.to_csv(OUTPUT_DIR / "factor_screen_subperiods.csv", index=False,
               encoding="utf-8-sig")
    return out


def train_test_perf(prep: dict, canon: dict, cfg=CFG) -> pd.DataFrame:
    """规范优化组合的训练/测试期绩效——样本外证据，不参与任何选择。"""
    from backtest import benchmark_returns, performance_metrics

    bench = benchmark_returns(prep["dates"], cfg)["bench"]
    r = canon["ret"]
    rows = []
    for label, mask in [("训练 2020–2022", r.index.year <= 2022),
                        ("测试 2023–2025", r.index.year > 2022),
                        ("全样本 2020–2025", slice(None))]:
        m = performance_metrics(r[mask], bench)
        rows.append({"区间": label, "年化超额": m["年化超额"],
                     "跟踪误差": m["跟踪误差"], "信息比率": m["信息比率"],
                     "超额最大回撤": m["超额最大回撤"],
                     "月度胜率": m["月度胜率"], "年化收益": m["年化收益"]})
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "oostrain_test.csv", index=False,
               encoding="utf-8-sig")
    return tbl


def proxy_benchmark_quality(prep: dict, cfg=CFG) -> pd.DataFrame:
    """披露权重代理（流通市值归一）自身的表现，供两处使用。

    1. 跟踪优化器以代理权重为目标，代理相对真实指数的 TE 是**优化器
       设计上的地板**（不代表实测 TE 的口径——实测 TE 是直接对 000905 算的）。
    2. 代理对价格指数年化 +1.87%，对**全收益**指数只剩 +0.24%——差出来的
       1.6pp 几乎全是分红（代理组合持有成分股、收益含分红；价格指数不含），
       不是「代理选股选得好」。两行并排放，这个口径问题就没法被误读。
    """
    from optimizer import proxy_tracking
    from backtest import benchmark_returns, performance_metrics

    pt = proxy_tracking(prep, cfg)
    m = pt["metrics"]
    rows = [
        {"项目": "代理基准年化收益", "数值": m["年化收益"]},
        {"项目": "代理基准相对价格指数年化超额", "数值": m["年化超额"]},
        {"项目": "代理基准相对价格指数跟踪误差", "数值": m["跟踪误差"]},
        {"项目": "代理基准信息比率", "数值": m["信息比率"]},
    ]
    tri = benchmark_returns(prep["dates"], cfg).get("tri")
    if tri is not None:
        m2 = performance_metrics(pt["ret"], tri)
        rows += [
            {"项目": "代理基准相对全收益指数年化超额", "数值": m2["年化超额"]},
            {"项目": "代理基准相对全收益指数跟踪误差", "数值": m2["跟踪误差"]},
        ]
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "proxy_benchmark_quality.csv", index=False,
               encoding="utf-8-sig")
    return tbl


# --------------------------------------------------------------------------- #
# C. 稳健性
# --------------------------------------------------------------------------- #
def robustness_params(prep: dict, cfg=CFG) -> pd.DataFrame:
    """参数网格：持股数 × 调仓频率，看超额/IR/TE 是否稳定。"""
    from backtest import (composite_scores, portfolio_backtest,
                          performance_metrics, benchmark_returns)
    returns, dates = prep["returns"], prep["dates"]
    scores = composite_scores(prep, cfg)
    bench = benchmark_returns(dates, cfg)["bench"]

    from backtest import MODELS
    labels = {k: lab for k, lab, _ in MODELS}

    monthly_price = prep["price"].reindex(dates)
    rows = []
    for top_n in [100, 150, 200, 250, 300]:
        for freq, step, ppy in [("月末", 1, 12.0), ("季末", 3, 4.0)]:
            sel_idx = dates[::step]
            sub_returns = monthly_price.reindex(sel_idx).pct_change(
                fill_method=None)
            for model, score in scores.items():
                sub_score = score.reindex(sel_idx)
                res = portfolio_backtest(
                    sub_score, sub_returns, sel_idx,
                    f"{model}_{top_n}_{freq}", cfg, top_n=top_n,
                    buy_rank=int(round(0.8 * top_n)),
                    sell_rank=int(round(1.3 * top_n)))
                m = performance_metrics(res["ret"], bench.reindex(sel_idx),
                                        periods_per_year=ppy)
                rows.append({
                    "模型": labels[model],
                    "持股数": top_n, "调仓": freq,
                    "年化超额": m["年化超额"], "信息比率": m["信息比率"],
                    "超额最大回撤": m["超额最大回撤"],
                    "跟踪误差": m["跟踪误差"], "夏普": m["夏普比率"],
                })
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "robustness_params.csv", index=False,
               encoding="utf-8-sig")
    return out


def robustness_subperiods(prep: dict, cfg=CFG, canon: dict | None = None
                          ) -> pd.DataFrame:
    """分年度超额：超额收益是否稳定，而不是靠某一年。

    `canon` 传入时把**主模型**（跟踪优化组合）作为第一行——分年度表如果
    只有等权消融档、没有主模型，README/PPT 就没法回答「2025 到底怎么了」。
    """
    from backtest import (composite_scores, portfolio_backtest,
                          benchmark_returns, CANONICAL_MODEL)
    returns, dates = prep["returns"], prep["dates"]
    scores = composite_scores(prep, cfg)
    bench = benchmark_returns(dates, cfg)["bench"]

    from backtest import MODELS
    labels = {k: lab for k, lab, _ in MODELS}

    rows = []
    if canon is not None:
        ex = (canon["ret"] - bench.reindex(canon["ret"].index)).dropna()
        row = {"模型": CANONICAL_MODEL[1]}
        for yr, s in ex.groupby(ex.index.year):
            row[str(yr)] = (1 + s).prod() - 1
        rows.append(row)
    for model, score in scores.items():
        res = portfolio_backtest(score, returns, dates, model, cfg)
        ex = (res["ret"] - bench.reindex(res["ret"].index)).dropna()
        g = ex.groupby(ex.index.year)
        row = {"模型": labels[model]}
        for yr, s in g:
            row[str(yr)] = (1 + s).prod() - 1
        rows.append(row)
    out = pd.DataFrame(rows).set_index("模型")
    out.to_csv(OUTPUT_DIR / "robustness_subperiods.csv",
               encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    out.T.plot(kind="bar", ax=ax, width=0.75)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("分年度超额收益（相对中证500）")
    ax.set_ylabel("超额收益")
    ax.grid(axis="y", ls=":", alpha=0.6)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "yearly_excess.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    return out


def rolling_ir(prep: dict, bt: dict, cfg=CFG, window: int = 24) -> None:
    """滚动 24 个月信息比率——公募指增路演最常被问的一张图。

    主模型（跟踪优化）画实线，等权消融档画细线，一眼看出构造层带来的稳定性差异。
    """
    from backtest import MODELS, CANONICAL_MODEL
    bench = bt["bench"]["bench"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    series = []
    if bt.get("canonical") is not None:
        series.append((bt["canonical"]["ret"], CANONICAL_MODEL))
    series += [(bt[k]["ret"], (k, lab, col)) for k, lab, col in MODELS]
    for ret, (_, label, color) in series:
        ex = (ret - bench.reindex(ret.index)).dropna()
        ir = (ex.rolling(window).mean() / ex.rolling(window).std(ddof=1)
              * np.sqrt(12))
        ax.plot(ir.index, ir.values, label=label, lw=1.6, color=color)
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_title(f"滚动 {window} 个月信息比率（相对中证500）")
    ax.set_ylabel("信息比率")
    ax.grid(ls=":")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "rolling_ir.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 总入口
# --------------------------------------------------------------------------- #
def capture_by_year(ret: pd.Series, bench: pd.Series,
                    name: str = "主模型") -> pd.DataFrame:
    """逐年的**上行/下行捕获率**与月度超额分布。

    全样本捕获率会把结构性问题平均掉：一个模型可以整体下行捕获 <1、上行
    捕获也 <1（即全年跑输），却在某些年份靠高下行捕获撑住超额。把捕获率
    按年拆开，才能回答「2025 的超额回吐是选股失效，还是上涨月没跟上」。
    """
    ret = ret.dropna()
    b = bench.reindex(ret.index).dropna()
    ret = ret.reindex(b.index)
    rows = []
    for yr, bb in b.groupby(b.index.year):
        rr = ret.reindex(bb.index)
        up, dn = bb > 0, bb < 0
        ex = (rr - bb)
        rows.append({
            "年份": int(yr), "模型": name,
            "基准收益": float((1 + bb).prod() - 1),
            "组合收益": float((1 + rr).prod() - 1),
            "年超额": float((1 + ex).prod() - 1),
            "上行捕获率": (float(rr[up].mean() / bb[up].mean())
                       if up.any() else np.nan),
            "下行捕获率": (float(rr[dn].mean() / bb[dn].mean())
                       if dn.any() else np.nan),
            "超额胜月占比": float((ex > 0).mean()),
            "最差月超额": float(ex.min()),
        })
    return pd.DataFrame(rows)


def stress_extremes(bt: dict, bench: pd.Series) -> pd.DataFrame:
    """样本内极端月份切片——**不是**情景模拟，只回答「历史上最差的月份有多差」。

    没有 2015/2018 这类极端样本，也没有赎回冲击模拟，所以这里只做三件事：
    最差单月 / 最差连续 3 个月 / 最差滚动 12 个月超额，以及基准最差 10 个月
    里各模型的平均超额。前两项看尾部，最后一项看「跌的时候有没有保护」。
    """
    from backtest import MODELS, CANONICAL_MODEL

    series = {}
    if bt.get("canonical") is not None:
        series[CANONICAL_MODEL[1]] = bt["canonical"]["ret"]
    for key, label, _ in MODELS:
        series[label] = bt[key]["ret"]

    rows = []
    for name, ret in series.items():
        ex = (ret - bench.reindex(ret.index)).dropna()
        b = bench.reindex(ex.index)
        worst10 = b.nsmallest(10).index

        def cum(start: str, end: str) -> float:
            s = ex.loc[start:end]
            return float((1 + s).prod() - 1) if len(s) else np.nan

        rows.append({
            "模型": name,
            "最差单月超额": float(ex.min()),
            "最差单月": ex.idxmin().strftime("%Y-%m"),
            "最差连续3月超额": float(
                ((1 + ex).rolling(3).apply(np.prod) - 1).min()),
            "最差滚动12月超额": float(
                ((1 + ex).rolling(12).apply(np.prod) - 1).min()),
            "基准最差10月平均超额": float(ex.loc[worst10].mean()),
            "2024年1月超额": cum("2024-01-01", "2024-01-31"),
            "2022年超额": cum("2022-01-01", "2022-12-31"),
            "2025年超额": cum("2025-01-01", "2025-12-31"),
        })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "stress_extremes.csv", index=False,
               encoding="utf-8-sig")
    return tbl


def run_factor_analysis(prep: dict, bt: dict, cfg=CFG,
                        pre_sel: dict | None = None) -> dict:
    print("\n" + "=" * 60)
    print("A. 三道门筛选候选（召回层；最终因子集由 A3 组合层决定）")
    print("=" * 60)
    screen = three_gate_screen(prep)
    print(screen.round(3).to_string(index=False))
    cands = screen.loc[screen["结论"] == "候选", "因子"].tolist()
    print(f"\n候选因子：{cands}")

    print("\n" + "=" * 60)
    print("A2. 候选池：全样本 / 训练 / 测试三窗口披露")
    print("=" * 60)
    if pre_sel is None:
        pool = candidate_pool(prep, cfg)
        sel = subset_search(prep, pool["pool"], cfg)
        dec = factor_decision(prep, pool["pool"], cfg,
                              capacity=sel["capacity"])
    else:
        pool, sel, dec = (pre_sel["pool_tbl"], pre_sel["sel"],
                          pre_sel["dec"])
    print(pool["table"].round(3).to_string(index=False))
    print(f"\n候选池：{pool['pool']}")

    print("\n" + "=" * 60)
    print("A3. 决定层：产品口径定因子集（不看组合期绩效）")
    print("=" * 60)
    print(dec["table"].round(3).to_string(index=False))
    print(f"\n必需因子：{'无（兜底）' if dec['fallback'] else '、'.join(dec['required'])}"
          f"；第二因子：{dec['second']}")
    print(f"最终因子集：{' + '.join(dec['selected'])}")

    print("\n" + "=" * 60)
    print("A4. 子集绩效披露（不参与选择）")
    print("=" * 60)
    sub_tbl = annotate_selected(sel["table"], dec["selected"])
    show = ["因子组合", "因子数", "train_信息比率", "test_信息比率",
            "全样本_信息比率", "容量损耗(pp)", "披露:后向剔除t",
            "披露:前向入选t", "选中"]
    print(sub_tbl[show].round(3).to_string(index=False))
    print(f"\n被否决的规则会选出：{' + '.join(sel['old_selected'])}"
          f"（后向路径 {' → '.join(sel['old_path'])}；"
          f"前向路径 {' → '.join(sel['old_forward_path'])}）")

    print("\n" + "=" * 60)
    print("B. 中性化效果（行业 + 市值）")
    print("=" * 60)
    neut = neutralization_effect(prep)
    print(neut.round(3).to_string(index=False))

    print("\n" + "=" * 60)
    print("B2. 因子组合并列（等权构造，描述性）")
    print("=" * 60)
    combo = composite_sensitivity(prep, cfg)
    print(combo.round(4).to_string(index=False))

    print("\n" + "=" * 60)
    print("B3. 因子组合并列（优化构造，A3 决定层的旁证）")
    print("=" * 60)
    combo_opt = combo_under_optimizer(prep, cfg, pool=pool["pool"])
    print(combo_opt.round(4).to_string(index=False))

    print("\n" + "=" * 60)
    print("C. 因子独立性（相关性 / 共线性）")
    print("=" * 60)
    corr = factor_corr(prep)
    vif = factor_vif(prep)
    print(corr.round(2).to_string())
    print("\nVIF：\n", vif.round(2).to_string(index=False))

    print("\n" + "=" * 60)
    print("D. 稳健性")
    print("=" * 60)
    rp = robustness_params(prep, cfg)
    rs = robustness_subperiods(prep, cfg, canon=bt.get("canonical"))
    print("\n参数网格（研究模型）：")
    print(rp[rp["模型"].str.startswith("研究")].round(3)
          .drop(columns=["模型"]).to_string(index=False))
    print("\n分年度超额：\n", rs.round(3).to_string())
    rolling_ir(prep, bt, cfg)

    print("\n" + "=" * 60)
    print("E. 样本外：子样本因子稳定性 + 训练/测试绩效 + 代理基准质量")
    print("=" * 60)
    subs = subperiod_stability(prep, cfg)
    print("\n子样本三道门槛：")
    print(subs.round(3).to_string(index=False))
    canon = bt.get("canonical")
    if canon is None:
        from optimizer import canonical_portfolio
        canon = canonical_portfolio(prep, cfg)
    oos = train_test_perf(prep, canon, cfg)
    print("\n规范优化组合的训练/测试绩效：")
    print(oos.round(4).to_string(index=False))
    pq = proxy_benchmark_quality(prep, cfg)
    print("\n权重代理基准质量（优化器的设计地板 + 分红口径）：")
    print(pq.to_string(index=False))

    print("\n" + "=" * 60)
    print("F. 逐年上行/下行捕获率（主模型 vs 等权研究模型）")
    print("=" * 60)
    bench = bt["bench"]["bench"]
    cap = pd.concat([
        capture_by_year(canon["ret"], bench,
                        f"主模型（{canon.get('name', '').split('（')[0]}）"),
        capture_by_year(bt["research"]["ret"], bench, "等权 top-250"),
    ], ignore_index=True)
    cap.to_csv(OUTPUT_DIR / "capture_by_year.csv", index=False,
               encoding="utf-8-sig")
    show = cap.pivot(index="年份", columns="模型",
                     values=["上行捕获率", "下行捕获率", "年超额"])
    print(show.round(4).to_string())

    stress = stress_extremes(bt, bench)
    print("\n极端月份切片（样本内，不是情景模拟）：")
    print(stress.round(4).to_string(index=False))

    return {"screen": screen, "candidates": cands, "stress": stress,
            "candidate_pool": pool, "subset_search": sel,
            "decision": dec, "subset_table": sub_tbl,
            "neutralization": neut,
            "combo": combo, "combo_optimizer": combo_opt, "corr": corr,
            "vif": vif, "robustness_params": rp,
            "robustness_subperiods": rs, "subperiod_stability": subs,
            "train_test": oos, "proxy_quality": pq, "capture": cap}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from factors import prepare
    from backtest import run_backtest
    p = prepare()
    run_factor_analysis(p, run_backtest(p))

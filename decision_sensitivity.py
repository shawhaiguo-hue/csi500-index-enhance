# -*- coding: utf-8 -*-
"""决策层敏感性：第二因子换人之后，**产品本身**会变成什么样。

只回答一个问题，不改变任何结论
--------------------------------
决定层（`factor_decision`）按预注册规则选出 BP + LowVol；同一份预注册的另一种读法
（第二因子必须与必需因子跨簇）会选出 LowVol + Accrual。README 与预注册文档里对此
只有「另一构造（C，参考 λ=3）下的旁证」，那不是产品口径。

本文件把差别补在产品口径下：**完全相同的构造**（行业分层抽样 B、n=250、等权 rank
合成、同一套中性化流水线、同一份成本假设），只换因子集，给出全样本/训练/测试绩效。

这不是一次新的选择，也不是事后挑因子——**产品结论仍是 BP + LowVol**。这张表存在的
唯一目的是让读者看到「如果按另一种读法，产品会是什么样」，而不是只有一句「可能会更好」。

第二部分（`decision_sensitivity_te.csv`）回答「Accrual 单因子的 IR 为什么更高」：
把 IR 拆成分子（超额）与分母（跟踪误差），再把跟踪误差里的 **β 偏离** 剥掉，
并在同一 TE 档位下（缩小持股数）重算一次，最后对 IR 差做配对块自举。
**这一部分同样只解释、不改变选择。**

用法：python decision_sensitivity.py   （只写 decision_sensitivity*.csv，不覆盖任何
其它结果文件）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from config import CFG, OUTPUT_DIR                            # noqa: E402

# (因子集, 说明)。顺序固定：产品结论在前，其余只作对照。
CASES = [
    (["BP", "LowVol"], "**产品**：预注册决定层的结论（容量判据选 BP）"),
    (["LowVol", "Accrual"], "同一预注册的跨簇读法（相关 0.01）"),
    (["BP", "Accrual"], "第二因子替换（相关 0.01，容量损耗 −0.40pp）"),
    (["Accrual"], "单因子：训练期 IR 的 argmax"),
    (["LowVol"], "单因子：兜底必需因子"),
    (["BP"], "单因子：现有第二因子"),
]


def _slice_metrics(w: pd.DataFrame, prep: dict, cfg) -> dict:
    """训练（≤2022）/ 测试（2023–2025）期的超额、TE、IR。"""
    from backtest import benchmark_returns, performance_metrics
    from optimizer import portfolio_from_weights

    dates = prep["dates"]
    r = pd.Series(portfolio_from_weights(w, prep, cfg)["ret"], index=dates)
    bench = benchmark_returns(dates, cfg)["bench"]
    out = {}
    for tag, msk in (("训练", r.index.year <= 2022),
                     ("测试", r.index.year > 2022)):
        m = performance_metrics(r[msk], bench)
        out[f"{tag}超额"] = m["年化超额"]
        out[f"{tag}TE"] = m["跟踪误差"]
        out[f"{tag}IR"] = m["信息比率"]
    return out


def run_decision_sensitivity(prep: dict, cfg=CFG) -> pd.DataFrame:
    """产品口径（B·n=250）下，逐因子集并列。"""
    from backtest import rank_composite
    from construction import stratified_sample, _weights_row

    rows = []
    for items, note in CASES:
        k = len(items)
        score = rank_composite(prep["factors"], items,
                               [1] * k, [1.0 / k] * k)
        w = stratified_sample(score, cfg.top_n, prep, cfg)
        row = {"因子集": " + ".join(items), "说明": note}
        row.update(_weights_row("B", w, prep, cfg))
        row.update(_slice_metrics(w, prep, cfg))
        rows.append(row)
    tbl = pd.DataFrame(rows).drop(columns=["构造"])
    tbl.to_csv(OUTPUT_DIR / "decision_sensitivity.csv", index=False,
               encoding="utf-8-sig")

    print("\n决策层敏感性（产品构造 B·n=250，只换因子集）：")
    show = ["因子集", "年化超额", "信息比率", "跟踪误差", "超额最大回撤",
            "月均换手", "容量(亿)", "训练IR", "测试超额", "测试IR"]
    print(tbl[show].round(4).to_string(index=False))
    return tbl


# --------------------------------------------------------------------------- #
# 第二部分：Accrual 单因子的 IR 为什么更高
# --------------------------------------------------------------------------- #
# (因子集, n)。产品与 Accrual 主档同 n=250；Accrual 再给两档更小的 n，
# 用持股集中度把它的 TE 推到产品所在的 [3%,8%] 区间，看 IR 是否站得住。
TE_CASES = [
    (["BP", "LowVol"], 250),
    (["Accrual"], 250),
    (["Accrual"], 200),
    (["Accrual"], 150),
    (["LowVol", "Accrual"], 250),
]
BOOT_N, BOOT_BLOCK, BOOT_SEED = 5000, 6.0, 20261108


def _weights_and_returns(items, n, prep, cfg=CFG):
    from backtest import rank_composite
    from construction import stratified_sample
    from optimizer import portfolio_from_weights

    k = len(items)
    score = rank_composite(prep["factors"], items, [1] * k, [1.0 / k] * k)
    w = stratified_sample(score, n, prep, cfg)
    r = pd.Series(portfolio_from_weights(w, prep, cfg)["ret"], index=prep["dates"])
    return w, r


def _beta_decomp(r: pd.Series, bench: pd.Series) -> dict:
    """超额、TE 与「β 调整后」的 α / 残差 TE / IR。

    β 调整：把相对基准的回归截距当作选股 α，β 拉回 1 后
    α_adj = 截距，残差 TE = std(回归残差)。这样可区分「选股赚的」与
    「β 偏离赢的」——β<1 时基准上涨月份天然跑不满，超额里有一部分是
    β 暴露的产物，不是选股。
    """
    df = pd.concat([r.rename("p"), bench.rename("b")], axis=1).dropna()
    beta, icpt = np.polyfit(df["b"], df["p"], 1)
    resid = df["p"] - (icpt + beta * df["b"])
    # 与 performance_metrics 同一口径：月度均值×12 / 标准差×√12
    ann = lambda s: s.mean() * 12                           # noqa: E731
    vol = lambda s: s.std(ddof=1) * np.sqrt(12)             # noqa: E731
    ex = df["p"] - df["b"]
    a_adj = icpt * 12
    return {"β": float(beta), "年化超额": ann(ex), "跟踪误差": vol(ex),
            "信息比率": ann(ex) / vol(ex), "α(β调整)": a_adj,
            "残差TE": vol(resid), "IR(β调整)": a_adj / vol(resid)}


def _paired_ir_boot(ex_a: np.ndarray, ex_p: np.ndarray) -> np.ndarray:
    """同一组块索引重采样两条超额序列，返回 IR_a − IR_p 的经验分布。"""
    rng = np.random.default_rng(BOOT_SEED)
    n, p = len(ex_a), 1.0 / BOOT_BLOCK
    diff = np.empty(BOOT_N)
    for k in range(BOOT_N):
        idx = np.empty(n, dtype=int)
        i = rng.integers(n)
        for t in range(n):
            idx[t] = i
            i = rng.integers(n) if rng.random() < p else (i + 1) % n
        a, q = ex_a[idx], ex_p[idx]
        ir = lambda s: s.mean() / s.std(ddof=1) * np.sqrt(12)   # noqa: E731
        diff[k] = ir(a) - ir(q)
    return diff


def run_te_matched(prep: dict, cfg=CFG) -> pd.DataFrame:
    from backtest import benchmark_returns, performance_metrics
    from construction import _weights_row

    dates = prep["dates"]
    bench = benchmark_returns(dates, cfg)["bench"]
    rows, streams = [], {}
    for items, n in TE_CASES:
        w, r = _weights_and_returns(items, n, prep, cfg)
        streams[(tuple(items), n)] = r
        row = {"因子集": " + ".join(items), "n": n}
        row.update(_beta_decomp(r, bench))
        for tag, msk in (("训练", r.index.year <= 2022),
                         ("测试", r.index.year > 2022)):
            mm = performance_metrics(r[msk], bench)
            row[f"{tag}超额"], row[f"{tag}IR"] = mm["年化超额"], mm["信息比率"]
        row["容量(亿)"] = _weights_row("B", w, prep, cfg)["容量(亿)"]
        rows.append(row)
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "decision_sensitivity_te.csv", index=False,
               encoding="utf-8-sig")

    ex_p = (streams[(("BP", "LowVol"), 250)] - bench).dropna()
    print("\nAccrual vs 产品：IR 差的配对块自举"
          f"（{BOOT_N} 次，平均块长 {BOOT_BLOCK:g} 月）")
    boot_rows = []
    for n in (250, 150):
        ex_a = (streams[(("Accrual",), n)] - bench).reindex(ex_p.index).dropna()
        d = _paired_ir_boot(ex_a.to_numpy(), ex_p.reindex(ex_a.index).to_numpy())
        lo, med, hi = np.percentile(d, [2.5, 50, 97.5])
        boot_rows.append({"对照": f"Accrual(n={n}) − BP+LowVol(250)",
                          "IR差点估计": tbl.loc[
                              (tbl["因子集"] == "Accrual") & (tbl["n"] == n),
                              "信息比率"].iloc[0]
                          - tbl.loc[tbl["因子集"] == "BP + LowVol", "信息比率"].iloc[0],
                          "自举中位": med, "95%下界": lo, "95%上界": hi,
                          "P(差>0)": float((d > 0).mean())})
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(OUTPUT_DIR / "decision_sensitivity_boot.csv", index=False,
                encoding="utf-8-sig")

    print("\n同构同口径，但把 β 偏离剥掉、并把 Accrual 推到产品 TE 档位：")
    show = ["因子集", "n", "β", "年化超额", "跟踪误差", "信息比率",
            "α(β调整)", "残差TE", "IR(β调整)", "训练IR", "测试超额", "测试IR",
            "容量(亿)"]
    print(tbl[show].round(4).to_string(index=False))
    print(boot.round(3).to_string(index=False))
    return tbl


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from factors import prepare
    _prep = prepare()
    run_decision_sensitivity(_prep)
    run_te_matched(_prep)

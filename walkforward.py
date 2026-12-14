# -*- coding: utf-8 -*-
"""前向选择（walk-forward）与块自举（block bootstrap）。

回答两个「换个人来复核」一定会问的问题
--------------------------------------
1. **选构造/选 λ 的规则本身，活得过样本外吗？**
   `construction_train_test.csv` 只有一次 2020–2022 / 2023–2025 的切分，测试期
   也在报告里被讨论过，算不上独立。这里改成逐月前向：第 t 个月只用 t 之前
   已实现的收益，按**同一条预先写定的规则**（TE ∈ [3%,8%] 下 IR 最大）在
   候选族 {A 等权, B 分层, C(λ) 一族} 里选一个，然后持有下一个月。候选模型
   本身是因果的（每期持仓只依赖当期数据），所以「先算好整条收益流、再逐月
   切片重选」与真前向没有任何信息差——这是本文件能做得便宜又诚实的原因。

2. **3.46% 的超额有多少是抽样噪声？**
   月度超额只有 72 个观测，IR 的标准误约 0.5（√((1+IR²/2)/T)），点估计
   本来就不该被当成精确值。这里用**平稳块自举**（Politis–Romano：块长服从
   均值为 6 个月的几何分布、首尾相接）重采 5000 次，给出年化超额、IR、
   超额最大回撤的 5%/50%/95% 分位。块自举而不是独立重采，是为了保留超额
   收益的短期自相关（行业轮动、风格切换造成的连月同向）。

口径
----
所有指标都同时给「对价格指数」与「对全收益指数」两版；净收益按管理费
1.0% + 托管费 0.15% 的年化折算。随机数种子固定，结果可复现。

用法：python walkforward.py        （只写 output/walkforward_*.csv、bootstrap_ci.csv）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from config import CFG, OUTPUT_DIR                       # noqa: E402

MIN_WINDOW = 24          # 至少 24 个月的已实现收益才允许做第一次选择
TE_LO, TE_HI = 0.03, 0.08
N_BOOT = 5000
MEAN_BLOCK = 6.0
SEED = 20261108


# --------------------------------------------------------------------------- #
# 候选模型：各自一条月度收益流（均已扣交易成本）
# --------------------------------------------------------------------------- #
def candidate_returns(prep: dict, cfg=CFG) -> pd.DataFrame:
    """A 等权 / B 行业分层 / C(λ 一族) 的月度收益流。

    全部复用主流程的同一套 alpha 分数与构造函数，不另起口径。
    """
    from backtest import rank_composite, portfolio_backtest
    from construction import stratified_sample
    from optimizer import (DEFAULT_LAMBDAS, context, optimized_weights,
                           portfolio_from_weights)

    score = rank_composite(prep["factors"], cfg.alpha_items,
                           cfg.alpha_signs, cfg.alpha_weights)
    out = {}
    a = portfolio_backtest(score, prep["returns"], prep["dates"], "A", cfg)
    out[f"A 等权{cfg.top_n}"] = a["ret"]
    wb = stratified_sample(score, cfg.top_n, prep, cfg)
    out["B 行业分层"] = portfolio_from_weights(wb, prep, cfg)["ret"]
    ctx = context(prep, cfg)
    for lam in DEFAULT_LAMBDAS:
        if lam <= 0:                     # λ=0 不是跟踪优化器，规则本来就排除
            continue
        w = optimized_weights(score, prep, lam, cfg, ctx=ctx)
        out[f"C λ={lam:g}"] = portfolio_from_weights(w, prep, cfg)["ret"]
    df = pd.concat(out, axis=1).sort_index()
    return df.dropna(how="any")


# --------------------------------------------------------------------------- #
# 1. 逐月前向选择
# --------------------------------------------------------------------------- #
def _window_stats(df: pd.DataFrame, bench: pd.Series, win: pd.DatetimeIndex,
                  te_lo: float, te_hi: float) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        r = df.loc[win, c]
        b = bench.reindex(win)
        ex = (r - b).dropna()
        te = ex.std(ddof=1) * np.sqrt(12)
        ann = ex.mean() * 12
        rows.append({"候选": c, "TE": te,
                     "IR": ann / te if te else np.nan,
                     "入选": bool(te_lo <= te <= te_hi)})
    return pd.DataFrame(rows)


def forward_selection(prep: dict, cfg=CFG) -> dict:
    """逐月按预设规则重选构造/λ，返回选择记录与净收益流。"""
    from backtest import benchmark_returns, performance_metrics, net_of_fees

    df = candidate_returns(prep, cfg)
    idx = df.index
    bench = benchmark_returns(idx, cfg)["bench"].reindex(idx)
    tri = benchmark_returns(idx, cfg)["tri"]
    tri = tri.reindex(idx) if tri is not None else None

    picks, wf_ret = [], []
    prev = "B 行业分层"                  # 第一次选择前的默认（= 产品基准构造）
    for i in range(MIN_WINDOW, len(idx)):
        win = idx[:i]
        st = _window_stats(df, bench, win, TE_LO, TE_HI)
        ok = st[st["入选"]]
        if len(ok):
            chosen = ok.loc[ok["IR"].idxmax(), "候选"]
            note = ""
        else:
            chosen = prev               # 区间内无候选 → 沿续上期，不临时改规则
            note = "无候选，沿续"
        row = st[st["候选"] == chosen].iloc[0]
        picks.append({"date": idx[i], "选中": chosen, "上一期": prev,
                      "窗口月数": len(win), "窗口TE": row["TE"],
                      "窗口IR": row["IR"],
                      "区间内候选数": int(len(ok)), "备注": note})
        wf_ret.append({"date": idx[i], "ret": float(df.loc[idx[i], chosen]),
                       "选中": chosen})
        prev = chosen

    sel = pd.DataFrame(picks).set_index("date")
    wf = pd.DataFrame(wf_ret).set_index("date")
    start = wf.index[0]

    rows = []
    cases = [("前向选择（规则自助）", wf["ret"]),
             ("固定 B（产品基准）", df.loc[start:, "B 行业分层"]),
             ("固定 C（λ=100，研究模型）", df.loc[start:, "C λ=100"])]
    for label, r in cases:
        for v_label, v in [("毛", r), ("净", net_of_fees(r, cfg))]:
            for b_label, b in [("价格指数", bench), ("全收益指数", tri)]:
                if b is None:
                    continue
                m = performance_metrics(v, b.reindex(v.index))
                rows.append({"模型": label, "收益口径": v_label,
                             "基准口径": b_label,
                             "评价期起": start.date(),
                             "样本月数": len(v),
                             "年化超额": m["年化超额"],
                             "跟踪误差": m["跟踪误差"],
                             "信息比率": m["信息比率"],
                             "超额最大回撤": m["超额最大回撤"],
                             "月度胜率": m["月度胜率"]})
    perf = pd.DataFrame(rows)

    sel.to_csv(OUTPUT_DIR / "walkforward_selection.csv",
               encoding="utf-8-sig")
    perf.to_csv(OUTPUT_DIR / "walkforward_perf.csv", index=False,
                encoding="utf-8-sig")
    wf["ret"].to_csv(OUTPUT_DIR / "walkforward_nav.csv",
                     encoding="utf-8-sig")

    print(f"\n前向选择（首 {MIN_WINDOW} 个月只用于估计，评价期 {start.date()} 起，"
          f"{len(wf)} 个月）：")
    print(perf[perf["收益口径"] == "毛"].round(4).to_string(index=False))
    cnt = sel["选中"].value_counts()
    print(f"选择结果：{dict(cnt)}；切换次数 "
          f"{int((sel['选中'] != sel['上一期']).sum())}")
    return {"selection": sel, "perf": perf, "ret": wf["ret"]}


# --------------------------------------------------------------------------- #
# 2. 平稳块自举
# --------------------------------------------------------------------------- #
def stationary_bootstrap(ex: np.ndarray, n_boot: int = N_BOOT,
                         mean_block: float = MEAN_BLOCK,
                         seed: int = SEED) -> pd.DataFrame:
    """Politis–Romano 平稳块自举，返回每次重采样的年化超额/IR/超额MDD。"""
    rng = np.random.default_rng(seed)
    n = len(ex)
    p = 1.0 / mean_block
    out = np.empty((n_boot, 3))
    for k in range(n_boot):
        idx = np.empty(n, dtype=int)
        i = rng.integers(n)
        for t in range(n):
            idx[t] = i
            if rng.random() < p:            # 新块开始
                i = rng.integers(n)
            else:                            # 块内续接（首尾相接）
                i = (i + 1) % n
        s = ex[idx]
        mu = s.mean() * 12
        sd = s.std(ddof=1) * np.sqrt(12)
        nav = np.cumprod(1 + s)
        mdd = float((nav / np.maximum.accumulate(nav) - 1).min())
        out[k] = (mu, mu / sd if sd else np.nan, mdd)
    return pd.DataFrame(out, columns=["年化超额", "信息比率", "超额最大回撤"])


def bootstrap_table(prep: dict, cfg=CFG) -> pd.DataFrame:
    """主模型（B）四格口径的块自举分位。"""
    from backtest import (benchmark_returns, net_of_fees, performance_metrics)
    from optimizer import canonical_portfolio

    canon = canonical_portfolio(prep, cfg)
    ret = canon["ret"]
    bench = benchmark_returns(ret.index, cfg)
    rows = []
    for v_label, v in [("毛", ret), ("净", net_of_fees(ret, cfg))]:
        for b_label, b in [("价格指数", bench["bench"]),
                           ("全收益指数", bench["tri"])]:
            if b is None:
                continue
            ex = (v - b.reindex(v.index)).dropna().to_numpy()
            sim = stationary_bootstrap(ex)
            m = performance_metrics(v, b)
            for metric, point in [("年化超额", m["年化超额"]),
                                  ("信息比率", m["信息比率"]),
                                  ("超额最大回撤", m["超额最大回撤"])]:
                q = sim[metric].quantile([0.05, 0.5, 0.95])
                rows.append({
                    "模型": "B 行业分层（主模型）",
                    "收益口径": v_label, "基准口径": b_label,
                    "指标": metric, "点估计": point,
                    "5%分位": q.loc[0.05], "中位": q.loc[0.5],
                    "95%分位": q.loc[0.95],
                    "P(年化超额>0)": float((sim["年化超额"] > 0).mean())
                    if metric == "年化超额" else np.nan,
                })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "bootstrap_ci.csv", index=False,
               encoding="utf-8-sig")
    print(f"\n块自举（{N_BOOT} 次，平均块长 {MEAN_BLOCK:g} 个月）：")
    print(tbl.round(4).to_string(index=False))
    return tbl


def run_walkforward(prep: dict, cfg=CFG) -> dict:
    wf = forward_selection(prep, cfg)
    bs = bootstrap_table(prep, cfg)
    return {"walkforward": wf, "bootstrap": bs}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from factors import prepare
    run_walkforward(prepare())

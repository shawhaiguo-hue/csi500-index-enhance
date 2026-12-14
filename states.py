# -*- coding: utf-8 -*-
"""状态归因：主模型的超额在哪些市场状态下成立、在哪些状态下消失。

回答一个报告里必须回答、但单看总 IR 看不出来的问题：
    3.46%/IR 0.98 是「哪里都能赚一点」还是「某两段行情赚完了全部」？

三种切分，**规则全部先写定**（states.py 顶部常量），不用收益率再去挑状态：

1. 牛 / 熊 / 震荡：按**上月为止**的基准 6 个月累计收益（ex-ante，可用信息）
2. 大盘占优 / 小盘占优 / 均衡：按上月为止 沪深300 − 中证500 的 6 个月相对收益
3. 基准急涨 / 急跌月：按**当月**基准收益的样本首/末 20%（同期的"事后"切分，
   回答"基准猛地跳一下时跟不跟得上"，不是信号）

状态滞后一期定义（切分 1、2）是有意的：状态在月初就能观测，所以表中的
条件超额是可以事先知道的，不是事后挑出来的一段。切分 3 是同期切分，只用于
描述"跟涨跟跌"能力，不作为可交易规则——两者在输出里分别标注。

输出：state_attribution.csv / state_attribution.png；函数返回 {切分: DataFrame}。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from config import CFG, OUTPUT_DIR                          # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---- 预先登记的切分规则（改这里等于改结论，改前先想清楚）----------------- #
TREND_WIN = 6            # 看过去 6 个月
TREND_UP, TREND_DN = 0.10, -0.10      # ±10% 以上算牛/熊
SIZE_WIN = 6
SIZE_THR = 0.03          # 沪深300 相对中证500 半年差 ±3pp
SHOCK_TAIL = 0.20        # 基准收益的首/末 20% 月份


# --------------------------------------------------------------------------- #
def _stats(name: str, state: str, ex: pd.Series, bench: pd.Series,
           port: pd.Series, rule: str) -> dict:
    """一个状态内的条件绩效（超额口径与全表一致）。"""
    ex = ex.dropna()
    if len(ex) == 0:
        return {}
    m_ex = ex.mean()
    ir = m_ex / ex.std(ddof=1) * np.sqrt(12) if len(ex) > 2 and ex.std(ddof=1) else np.nan
    pair = pd.concat([port.rename("p"), bench.rename("b")], axis=1).reindex(ex.index).dropna()
    beta = (pair["p"].cov(pair["b"]) / pair["b"].var()
            if len(pair) > 3 and pair["b"].var() else np.nan)
    return {
        "切分": name, "状态": state, "规则": rule,
        "月数": len(ex),
        "基准月均": bench.reindex(ex.index).mean(),
        "组合月均": port.reindex(ex.index).mean(),
        "超额月均": m_ex,
        "超额年化(简单)": m_ex * 12,
        "状态内IR(年化)": ir,
        "月胜率": (ex > 0).mean(),
        "最差单月超额": ex.min(),
        "最好单月超额": ex.max(),
        "状态内累计超额": float(np.prod(1 + ex) - 1),
        "β(对基准)": beta,
    }


def _bucket(ex: pd.Series, port: pd.Series, bench: pd.Series,
            cond: pd.Series, labels: dict, name: str, rule: str) -> pd.DataFrame:
    rows = []
    cond = cond.reindex(ex.index)
    for lab in labels.values():
        sel = ex.index[cond == lab]
        r = _stats(name, lab, ex.reindex(sel), bench, port, rule)
        if r:
            rows.append(r)
    r = _stats(name, "全样本", ex, bench, port, "—")
    if r:
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def run_states(prep: dict, bt: dict, cfg=CFG) -> dict:
    """按三种市场状态切片主模型的超额。"""
    canon = bt.get("canonical")
    if canon is None:
        from optimizer import canonical_portfolio
        canon = canonical_portfolio(prep, cfg)

    bench_all = bt["bench"]
    bench = bench_all["bench"].dropna()
    alt = bench_all.get("alt")
    ret = canon["ret"]

    idx = ret.index.intersection(bench.index)
    ret, bench = ret.reindex(idx), bench.reindex(idx)
    ex = (ret - bench).dropna()
    idx = ex.index
    ret, bench = ret.reindex(idx), bench.reindex(idx)

    out = {}

    # 1. 牛熊：上月为止的基准 6 个月累计收益
    # 标签写成「前期大涨/大跌」而不是「牛市/熊市」：状态由**过去 6 个月**定义，
    # 当月收益可正可负（大跌之后常有反弹），叫熊市会让人误读状态内的基准收益。
    trail = ((1 + bench).rolling(TREND_WIN).apply(np.prod, raw=True) - 1).shift(1)
    trend = pd.Series("前期震荡", index=idx, dtype=object)
    trend[trail.reindex(idx) >= TREND_UP] = "前期大涨"
    trend[trail.reindex(idx) <= TREND_DN] = "前期大跌"
    trend[trail.reindex(idx).isna()] = "样本不足"
    out["牛熊"] = _bucket(ex, ret, bench, trend,
                          {"up": "前期大涨", "dn": "前期大跌", "fl": "前期震荡",
                           "na": "样本不足"}, "牛熊",
                          f"上月为止基准{TREND_WIN}月累计 ≥{TREND_UP:+.0%}/"
                          f"≤{TREND_DN:+.0%}（ex-ante）")

    # 2. 大小盘：沪深300 − 中证500 的 6 个月相对收益
    if alt is not None:
        rid = (1 + bench).rolling(SIZE_WIN).apply(np.prod, raw=True) \
            / (1 + alt.reindex(idx)).rolling(SIZE_WIN).apply(np.prod, raw=True) - 1
        rid = rid.shift(1)
        size = pd.Series("均衡", index=idx, dtype=object)
        size[rid.reindex(idx) >= SIZE_THR] = "前期大盘占优"
        size[rid.reindex(idx) <= -SIZE_THR] = "前期小盘占优"
        size[rid.reindex(idx).isna()] = "样本不足"
        out["大小盘"] = _bucket(ex, ret, bench, size,
                                {"lg": "前期大盘占优", "sm": "前期小盘占优",
                                 "mid": "均衡", "na": "样本不足"}, "大小盘",
                                f"上月为止 沪深300−中证500 {SIZE_WIN}月相对收益"
                                f" ≥±{SIZE_THR:.0%}（ex-ante）")

    # 3. 基准急涨 / 急跌月：当月基准收益的首/末 20%（同期切分，非信号）
    lo, hi = bench.quantile(SHOCK_TAIL), bench.quantile(1 - SHOCK_TAIL)
    shock = pd.Series("常态", index=idx, dtype=object)
    shock[bench.reindex(idx) >= hi] = "基准急涨月"
    shock[bench.reindex(idx) <= lo] = "基准急跌月"
    out["基准跳跃"] = _bucket(ex, ret, bench, shock,
                              {"up": "基准急涨月", "dn": "基准急跌月",
                               "nm": "常态"}, "基准跳跃",
                              f"当月基准收益 首/末 {SHOCK_TAIL:.0%}（同期切分）")

    tbl = pd.concat(out.values(), ignore_index=True)
    tbl.to_csv(OUTPUT_DIR / "state_attribution.csv", index=False,
               encoding="utf-8-sig")

    # 图：各状态的超额年化（只画有意义的组，全样本作虚线参照）
    groups = [g for g in tbl["状态"].unique() if g != "全样本"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    vals = [tbl.loc[tbl["状态"] == g, "超额年化(简单)"].iloc[0] * 100
            for g in groups]
    colors = ["#c0504d" if v < 0 else "#4f81bd" for v in vals]
    ax.bar(range(len(groups)), vals, color=colors)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(tbl.loc[tbl["状态"] == "全样本", "超额年化(简单)"].iloc[0] * 100,
               color="gray", ls="--", lw=1, label="全样本")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=20, ha="right")
    ax.set_ylabel("条件超额（年化，%）")
    ax.set_title("主模型超额分市场状态（状态为月初可观测口径，基准跳跃为同期切分）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "state_attribution.png", dpi=150)
    plt.close(fig)

    print("\n状态归因（主模型，毛超额 vs 中证500）：")
    cols = ["切分", "状态", "月数", "基准月均", "超额月均", "超额年化(简单)",
            "状态内IR(年化)", "月胜率", "最差单月超额", "β(对基准)"]
    print(tbl[cols].round(4).to_string(index=False))
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from factors import prepare
    from backtest import run_backtest
    p = prepare()
    b = run_backtest(p)
    b["canonical"] = __import__("optimizer").canonical_portfolio(p)
    run_states(p, b)

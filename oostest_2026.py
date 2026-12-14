# -*- coding: utf-8 -*-
"""2026 真实样本外检验（OOS）。

纪律
----
- **参数全部冻结在 2025-12-31 口径**：因子集 {BP, LowVol}、构造 B（行业分层
  抽样 n=250）、费率/门槛/中性化全部沿用 `config.CFG`，只把 `end` 延到
  2026-10-31。不重新跑因子筛选、不重选 λ、不按 2026 结果改任何参数。
- 2026 的 10 个月只用于**如实汇报**，不参与任何选择。

复用现有单一事实来源 `optimizer.canonical_portfolio`（B 构造），因此 OOS 组合
的构造逻辑与主回测完全一致。

输出
----
output/oostest_2026_summary.csv   汇总（价格/TRI/沪深300 × 毛/净 × 全样本/2025/2026）
output/oostest_2026_monthly.csv   2026 逐月组合、基准、超额、换手
output/oostest_2026_decomp.csv    TE 拆解：策略 vs 等权、等权 vs 指数、市值代理 vs 指数
output/oostest_2026_nav.png       2026 超额净值（对价格与 TRI）
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.stdout.reconfigure(encoding="utf-8")

from config import CFG, OUTPUT_DIR                          # noqa: E402
from factors import prepare, load_membership                 # noqa: E402
from backtest import (benchmark_returns, performance_metrics,  # noqa: E402
                      net_of_fees)
from optimizer import (canonical_portfolio, portfolio_from_weights,  # noqa: E402
                       benchmark_weights)

START_OOS = pd.Timestamp("2026-01-01")
END_OOS = pd.Timestamp("2026-10-31")
YEAR_2025 = (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"))


def _beta(ret: pd.Series, bench: pd.Series) -> float:
    pair = pd.concat([ret.rename("p"), bench.rename("b")], axis=1).dropna()
    if len(pair) < 3:
        return float("nan")
    return float(pair["p"].cov(pair["b"]) / pair["b"].var())


def _tstat(ex: pd.Series) -> float:
    """月度超额的 t 值（非年化，直接检验均值是否为 0）。"""
    ex = ex.dropna()
    return float(ex.mean() / (ex.std(ddof=1) / np.sqrt(len(ex)))) \
        if len(ex) > 2 and ex.std(ddof=1) > 0 else float("nan")


def _slice(series: pd.Series, lo, hi) -> pd.Series:
    s = series.dropna()
    return s[(s.index >= lo) & (s.index <= hi)]


def _row(label: str, ret: pd.Series, bench: pd.Series, lo, hi,
         turnover: pd.Series, net: bool = False) -> dict:
    r = _slice(ret, lo, hi)
    if net:
        r = _slice(net_of_fees(ret, CFG), lo, hi)
    b = _slice(bench, lo, hi)
    m = performance_metrics(r, b)
    ex = (r - b).dropna()
    return {
        "口径": label,
        "区间": f"{lo.date()} ~ {hi.date()}",
        "月数": len(ex),
        "区间累计": float((1 + r).prod() - 1),
        "基准累计": float((1 + b).prod() - 1),
        "年化收益": m["年化收益"],
        "年化超额": m["年化超额"],
        "信息比率": m["信息比率"],
        "跟踪误差": m["跟踪误差"],
        "超额最大回撤": m["超额最大回撤"],
        "月度胜率": m["月度胜率"],
        "t值(月超额)": _tstat(ex),
        "β": _beta(r, b),
        "月均换手": float(_slice(turnover, lo, hi).mean()),
    }


def _decomp(port, bench, ew, proxy, lo, hi) -> list[dict]:
    """把 TE 拆成三块：选股/抽样（策略 vs 等权）、等权 vs 指数、市值代理 vs 指数。"""
    out = []
    for name, a, b in [("策略 vs 中证500", port, bench),
                       ("等权全成分 vs 中证500", ew, bench),
                       ("流通市值代理 vs 中证500", proxy, bench),
                       ("策略 vs 等权全成分", port, ew),
                       ("策略 vs 流通市值代理", port, proxy)]:
        x = pd.DataFrame({"a": _slice(a, lo, hi), "b": _slice(b, lo, hi)}).dropna()
        d = x["a"] - x["b"]
        out.append({"区间": f"{lo.date()}~{hi.date()}", "对比": name,
                    "TE": float(d.std(ddof=1) * np.sqrt(12)),
                    "累计差": float((1 + x["a"]).prod() - (1 + x["b"]).prod())})
    return out


def main() -> None:
    cfg = replace(CFG, end="2026-10-31")

    # 参数冻结自检：除 end 外必须与主模型完全一致
    frozen = ["alpha_items", "alpha_signs", "alpha_weights",
              "canonical_construction", "top_n", "comsn", "min_adv",
              "use_pit_membership", "opt_lambda_te", "mgmt_fee", "custody_fee"]
    for k in frozen:
        assert getattr(cfg, k) == getattr(CFG, k), f"参数未冻结: {k}"
    print("参数冻结自检通过：", {k: getattr(cfg, k) for k in frozen})

    print("\n载入数据并构建因子（end=2026-10-31）...")
    prep = prepare(cfg)
    dates = prep["dates"]
    ret_all, turnover = prep["returns"], None
    print(f"  月末样本 {len(dates)} 期：{dates[0].date()} ~ {dates[-1].date()}")
    if dates[-1] < pd.Timestamp("2026-10-01"):
        raise SystemExit("数据未扩展到 2026-10，先跑 extend_2026.py")

    print("\n构造主模型 B（参数冻结）...")
    canon = canonical_portfolio(prep, cfg)
    w = canon["weights"]
    res = portfolio_from_weights(w, prep, cfg)
    ret = pd.Series(res["ret"], index=dates)
    turnover = pd.Series(res["turnover"], index=dates)

    bm = benchmark_returns(dates, cfg)
    bench, tri, alt = bm["bench"], bm["tri"], bm["alt"]
    if tri is None:
        raise SystemExit("缺少 csi500_total_return.csv（TRI）")

    rows = []
    full_lo, full_hi = dates[0], dates[-1]
    train_hi = pd.Timestamp("2025-12-31")
    for label, b in [("中证500价格", bench), ("中证500全收益", tri),
                     ("沪深300", alt)]:
        for net in (False, True):
            tag = f"{label}·{'净' if net else '毛'}"
            rows.append(_row(f"训练期 {tag}", ret, b, full_lo, train_hi,
                             turnover, net))
            rows.append(_row(f"全样本 {tag}", ret, b, full_lo, full_hi,
                             turnover, net))
            rows.append(_row(f"2025 {tag}", ret, b, *YEAR_2025, turnover, net))
            rows.append(_row(f"2026OOS {tag}", ret, b, START_OOS, END_OOS,
                             turnover, net))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "oostest_2026_summary.csv", index=False,
               encoding="utf-8-sig")

    # 2026 逐月
    mask = (dates >= START_OOS) & (dates <= END_OOS)
    mon = pd.DataFrame({
        "组合": ret[mask], "中证500": bench.reindex(dates)[mask],
        "超额": (ret - bench.reindex(dates))[mask],
        "全收益": tri.reindex(dates)[mask],
        "超额_TRI": (ret - tri.reindex(dates))[mask],
        "沪深300": alt.reindex(dates)[mask],
        "单边换手": turnover[mask],
    })
    mon.index.name = "date"
    mon.to_csv(OUTPUT_DIR / "oostest_2026_monthly.csv",
               encoding="utf-8-sig")

    # ---- TE 拆解：等权 / 市值代理（t-1 权重，无前视）----
    mem = load_membership(cfg).reindex(dates).ffill().fillna(False)
    ew = pd.Series([float(ret_all.loc[d][mem.loc[d] & ret_all.loc[d].notna()]
                          .mean()) for d in dates], index=dates)
    wb = benchmark_weights(prep).reindex(index=dates, columns=ret_all.columns)
    prev = wb.shift(1).loc[dates]
    prev = prev.where(mem.shift(1).reindex(dates).fillna(False), 0.0).fillna(0.0)
    prev = prev.div(prev.sum(axis=1), axis=0)
    proxy = (ret_all * prev).sum(axis=1)

    dec = []
    for tag, (lo, hi) in {"2024": (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31")),
                          "2025": YEAR_2025,
                          "2026OOS": (START_OOS, END_OOS)}.items():
        for r_ in _decomp(ret, bench, ew, proxy, lo, hi):
            dec.append({"区间": tag, **{k: v for k, v in r_.items() if k != "区间"}})
    dec_tbl = pd.DataFrame(dec)
    dec_tbl.to_csv(OUTPUT_DIR / "oostest_2026_decomp.csv", index=False,
                   encoding="utf-8-sig")

    print("\n=== 2026 真实样本外（2026-01 ~ 2026-10，10 个月）===")
    show = tbl[tbl["口径"].str.startswith("2026OOS")][
        ["口径", "区间累计", "基准累计", "年化超额", "信息比率", "跟踪误差",
         "超额最大回撤", "月度胜率", "t值(月超额)", "β", "月均换手"]]
    print(show.round(4).to_string(index=False))

    print("\n=== 同口径的历史区间（对照）===")
    hist = tbl[tbl["口径"].str.contains("中证500价格")][
        ["口径", "月数", "区间累计", "基准累计", "年化超额", "信息比率",
         "跟踪误差", "超额最大回撤", "月度胜率", "β"]]
    print(hist.round(4).to_string(index=False))

    print("\n=== TE 拆解（跟踪误差从哪来）===")
    print(dec_tbl.round(4).to_string(index=False))

    print(f"\n  2026 行业最大偏离(中位) {canon['industry_dev'].loc[START_OOS:END_OOS]['行业最大偏离'].median():.2%}")
    print(f"  2026 有效持股 {float(canon['effective_n'].loc[START_OOS:END_OOS].mean()):.1f}")

    # 图：2026 超额净值
    ex = (ret - bench.reindex(dates))[mask].dropna()
    ex_tri = (ret - tri.reindex(dates))[mask].dropna()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(ex.index, (1 + ex).cumprod(), label="对中证500价格")
    ax.plot(ex_tri.index, (1 + ex_tri).cumprod(), label="对中证500全收益")
    ax.axhline(1.0, color="gray", lw=0.8, ls="--")
    ax.set_title("2026 OOS 超额净值（参数冻结，10 个月）")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "oostest_2026_nav.png", dpi=150)
    plt.close(fig)

    print(f"\n结果已写入 {OUTPUT_DIR}/oostest_2026_*")


if __name__ == "__main__":
    main()

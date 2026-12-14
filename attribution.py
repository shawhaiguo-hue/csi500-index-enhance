# -*- coding: utf-8 -*-
"""收益归因与风险分析。

1. Fama-MacBeth 横截面回归：逐月用「上月末因子暴露」解释「本月个股收益」，
   得到各因子的月度收益序列。
2. 把研究模型组合的月度收益回归到因子收益序列上：
       组合收益 = alpha(截距) + Σ beta_k · 因子收益_k + 残差
   beta_k 即组合对因子的平均暴露，beta_k·mean(f_k) 为因子贡献。
3. 风险分析：系统/特质波动拆分、回撤、组合因子暴露时序、极端月份。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from config import CFG, OUTPUT_DIR                          # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Fama-MacBeth 表：全部候选 + 规模，用来展示「哪些因子有溢价、我们主动放弃了什么」
FM_FACTORS = ["BP", "ROE", "Growth", "Reversal", "Liquidity", "LowVol",
              "Accrual", "AssetTurn", "GrossProf", "ROEStab", "MV"]
# 组合归因只用组合真正使用的 alpha 因子。规模(MV)已经在中性化里被剥离，
# 把它塞进时间序列回归会产生极不稳定的载荷（共线 + 样本短），
# 使贡献度加起来超过 100%，没有经济含义。
ATTR_FACTORS = list(CFG.alpha_items)


# --------------------------------------------------------------------------- #
# Fama-MacBeth 因子收益
# --------------------------------------------------------------------------- #
def fama_macbeth(prep: dict, factors=FM_FACTORS) -> pd.DataFrame:
    """逐月横截面回归 ret[t+1] ~ factor[t]，返回月度因子收益（index=收益月）。"""
    f, ret, dates = prep["factors"], prep["returns"], prep["dates"]
    rows = []
    for i in range(len(dates) - 1):
        X = pd.concat([f[k].iloc[i] for k in factors], axis=1)
        X.columns = factors
        df = pd.concat([X, ret.iloc[i + 1].rename("y")], axis=1).dropna()
        if len(df) < 30:
            rows.append([np.nan] * (1 + len(factors)))
            continue
        A = np.column_stack([np.ones(len(df)), df[factors].values])
        beta, *_ = np.linalg.lstsq(A, df["y"].values, rcond=None)
        rows.append(beta)
    cols = ["const"] + factors
    return pd.DataFrame(rows, index=dates[1:], columns=cols)


def fm_summary(factor_ret: pd.DataFrame) -> pd.DataFrame:
    """因子收益均值与 t 值（Newey-West 未做，简单 t = mean/(std/sqrt(n))）。"""
    out = []
    n = len(factor_ret)
    for c in factor_ret.columns:
        s = factor_ret[c].dropna()
        out.append({"因子": c, "月均收益": s.mean(),
                    "月标准差": s.std(ddof=1),
                    "t值": s.mean() / (s.std(ddof=1) / np.sqrt(n))})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# 组合收益归因（时间序列回归到因子收益）
# --------------------------------------------------------------------------- #
def attribute(port_ret: pd.Series, factor_ret: pd.DataFrame,
              factors=ATTR_FACTORS) -> dict:
    """把组合月度收益分解为 alpha + 各因子贡献 + 残差。"""
    df = pd.concat([port_ret.rename("port"), factor_ret[factors]], axis=1).dropna()
    y = df["port"].values
    X = df[factors].values
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    alpha, loadings = beta[0], beta[1:]
    fitted = A @ beta
    resid = y - fitted
    r2 = 1 - resid.var() / y.var() if y.var() else np.nan

    contrib = loadings * df[factors].mean().values
    table = pd.DataFrame({
        "项目": ["alpha(截距)"] + [f"因子贡献:{k}" for k in factors] + ["残差"],
        "月均贡献": np.r_[alpha, contrib, y.mean() - alpha - contrib.sum()],
        "占比": np.r_[alpha, contrib,
                     y.mean() - alpha - contrib.sum()] / y.mean(),
    })
    return {"beta": pd.Series(loadings, index=factors), "alpha": alpha,
            "r2": r2, "table": table, "resid": pd.Series(resid, index=df.index),
            "fitted": pd.Series(fitted, index=df.index)}


# --------------------------------------------------------------------------- #
# 风险分析
# --------------------------------------------------------------------------- #
def exposure_series(weights: pd.DataFrame, prep: dict,
                    factors=ATTR_FACTORS) -> pd.DataFrame:
    """组合各期因子暴露 = 持仓权重 × 当期因子 z 值 的加权和。"""
    f = prep["factors"]
    expo = {}
    for k in factors:
        expo[k] = (weights * f[k].fillna(0)).sum(axis=1)
    return pd.DataFrame(expo)


def risk_summary(nav: pd.Series, attr: dict) -> pd.DataFrame:
    ret = nav.pct_change(fill_method=None).dropna()
    ann_vol = ret.std(ddof=1) * np.sqrt(12)
    sys_share = attr["r2"]
    rows = [
        {"指标": "年化波动", "数值": ann_vol},
        {"指标": "系统风险占比(R²)", "数值": sys_share},
        {"指标": "特质风险占比", "数值": 1 - sys_share},
        {"指标": "最大回撤", "数值": (nav / nav.cummax() - 1).min()},
        {"指标": "最差单月", "数值": ret.min()},
        {"指标": "最好单月", "数值": ret.max()},
        {"指标": "月胜率(>中证500)", "数值": np.nan},  # 由调用方填充
    ]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 绘图与落盘
# --------------------------------------------------------------------------- #
def make_plots(factor_ret: pd.DataFrame, expo: pd.DataFrame,
               nav: pd.Series, bench: pd.Series) -> None:
    # 因子累计收益
    fig, ax = plt.subplots(figsize=(9, 5))
    (1 + factor_ret[FM_FACTORS].fillna(0)).cumprod().plot(ax=ax, lw=1.4)
    ax.set_title("Fama-MacBeth 因子累计收益")
    ax.set_ylabel("累计收益")
    ax.grid(ls=":")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "attr_factor_returns.png",
                                    dpi=150, bbox_inches="tight"); plt.close(fig)

    # 组合因子暴露时序
    fig, ax = plt.subplots(figsize=(9, 5))
    expo.plot(ax=ax, lw=1.3)
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_title("研究模型组合因子暴露（加权 z 值）")
    ax.set_ylabel("暴露")
    ax.grid(ls=":")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "attr_exposures.png",
                                    dpi=150, bbox_inches="tight"); plt.close(fig)

    # 回撤
    dd = nav / nav.cummax() - 1
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(dd.index, dd.values, 0, color="#c0392b", alpha=0.4)
    ax.set_title("研究模型回撤")
    ax.set_ylabel("回撤")
    ax.grid(ls=":")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "attr_drawdown.png",
                                    dpi=150, bbox_inches="tight"); plt.close(fig)


def beta_analysis(port_ret: pd.Series, bench_ret: pd.Series) -> pd.DataFrame:
    """相对中证500 的 β 与 α：逐年 + 全样本。

    指数增强最容易被忽略的一件事是 **β 不为 1**。若组合 β < 1，基准上涨的
    月份天然跑不满（上行捕获 < 1），下行月份也会跌得少（下行捕获 < 1）——
    表现为「超额靠防守而非进攻」。把 β 按年拆开，才能区分「2025 跑输」
    是选股失效，还是 β 偏低在单边上涨市里的结构性拖累。
    """
    df = pd.concat([port_ret.rename("p"), bench_ret.rename("b")],
                   axis=1).dropna()
    rows = []
    groups = [(int(y), g) for y, g in df.groupby(df.index.year)]
    groups.append(("全样本", df))
    for label, g in groups:
        if len(g) < 6:
            continue
        x, y = g["b"].to_numpy(), g["p"].to_numpy()
        b, a = np.polyfit(x, y, 1)
        resid = y - (a + b * x)
        r2 = 1 - resid.var() / y.var() if y.var() else np.nan
        rows.append({"年份": label, "β": float(b), "α(月均)": float(a),
                     "R²": float(r2), "样本月数": len(g),
                     "跟踪误差": float(resid.std(ddof=1) * np.sqrt(12))})
    return pd.DataFrame(rows)


def relative_exposure(weights: pd.DataFrame, prep: dict,
                      factors=None) -> pd.DataFrame:
    """组合相对**指数代理**的风格暴露：Σ(w_i − wb_i)·z_i。

    绝对暴露会被基准自身的风格带偏（例如大市值股票天然 BP 低），只有
    **相对**暴露才回答「我们比指数多押了什么」。市值中性化做得好，MV 的相对
    暴露应接近 0；显著为负则说明组合仍偏小盘，那部分收益不是选股 alpha。
    """
    from optimizer import benchmark_weights

    # 默认看组合真正使用的 alpha 因子 + 规模（规模用来验证中性化是否有效）。
    if factors is None:
        factors = tuple(ATTR_FACTORS) + ("MV",)
    wb = benchmark_weights(prep, prep["dates"]).fillna(0.0)
    wb = wb.reindex(index=weights.index, columns=weights.columns).fillna(0.0)
    d = weights.fillna(0.0) - wb
    f = prep["factors"]
    rows = []
    for k in factors:
        z = f[k].reindex(index=weights.index, columns=weights.columns)
        s = (d * z).sum(axis=1)
        rows.append({"因子": k, "相对暴露(均值)": float(s.mean()),
                     "相对暴露(标准差)": float(s.std(ddof=1)),
                     "正暴露期占比": float((s > 0).mean())})
    return pd.DataFrame(rows)


def run_attribution(prep: dict, bt: dict, cfg=CFG) -> dict:
    """完整归因：FM 因子收益 → 组合分解 → 风险指标。使用规范优化组合。"""
    canon = bt.get("canonical")
    if canon is None:
        from optimizer import canonical_portfolio
        canon = canonical_portfolio(prep, cfg)
    factor_ret = fama_macbeth(prep)
    fsum = fm_summary(factor_ret)
    # 用组合相对中证500 的**超额收益**做归因：这才是公募指增的评价对象
    bench_ret = bt["bench"]["bench"]
    port_ex = (canon["ret"]
               - bench_ret.reindex(canon["ret"].index)).dropna()
    attr = attribute(port_ex, factor_ret)
    expo = exposure_series(canon["weights"], prep)

    nav = canon["nav"]
    ret = nav.pct_change(fill_method=None).dropna()
    ex = (ret - bench_ret.reindex(ret.index)).dropna()
    winrate = (ex > 0).mean()

    risk = risk_summary(nav, attr)
    risk.loc[risk["指标"] == "月胜率(>中证500)", "数值"] = winrate

    beta_tbl = beta_analysis(ret, bench_ret)
    rel_expo = relative_exposure(canon["weights"], prep)

    factor_ret.to_csv(OUTPUT_DIR / "attr_factor_returns.csv", encoding="utf-8-sig")
    fsum.to_csv(OUTPUT_DIR / "attr_fm_summary.csv", index=False,
                encoding="utf-8-sig")
    attr["table"].to_csv(OUTPUT_DIR / "attr_contribution.csv", index=False,
                         encoding="utf-8-sig")
    expo.to_csv(OUTPUT_DIR / "attr_exposures.csv", encoding="utf-8-sig")
    risk.to_csv(OUTPUT_DIR / "attr_risk_summary.csv", index=False,
                encoding="utf-8-sig")
    beta_tbl.to_csv(OUTPUT_DIR / "attr_beta.csv", index=False,
                    encoding="utf-8-sig")
    rel_expo.to_csv(OUTPUT_DIR / "attr_relative_exposure.csv", index=False,
                    encoding="utf-8-sig")

    make_plots(factor_ret, expo, nav, bench_ret)

    print("\nFama-MacBeth 因子收益：")
    print(fsum.round(5).to_string(index=False))
    print("\n研究模型超额收益归因（相对中证500）：")
    print(attr["table"].round(4).to_string(index=False))
    print(f"\n回归 R² = {attr['r2']:.3f}")
    print("\n风险指标：")
    print(risk.round(4).to_string(index=False))
    print("\n相对中证500 的 β / α（逐年）：")
    print(beta_tbl.round(4).to_string(index=False))
    print("\n相对指数代理的风格暴露（Σ(w−wb)·z）：")
    print(rel_expo.round(4).to_string(index=False))
    return {"factor_ret": factor_ret, "fm_summary": fsum,
            "attr": attr, "exposures": expo, "risk": risk,
            "beta": beta_tbl, "relative_exposure": rel_expo}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from factors import prepare
    from backtest import run_backtest
    p = prepare()
    run_attribution(p, run_backtest(p))

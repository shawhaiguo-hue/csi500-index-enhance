# -*- coding: utf-8 -*-
"""产品层：公募中证500 指数增强的产品要素。

这一层回答「这个产品能管多少钱、以什么条件卖、投资者拿到的净收益是多少」，
它反过来约束前面两层能说的话。

三件事
------
1. **费率侵蚀**：公募只收管理费 + 托管费，**没有业绩提成**（那是私募/专户的
   做法）。按 管理费 1.0% + 托管费 0.15% 计，看净收益还剩多少。
2. **容量**：三个层次。(a) 组合层面 AUM ≤ p×ΣADV（理论值）；
   (b) 单票层面 AUM ≤ p×min(ADV_i/w_i)（p = 单票不超日均成交额 10%）；注意优化器
   本身已带 10%·ADV/AUM 的逐股上限，所以 (b) 在约束有效时会恒等于目标规模，
   只能当诊断量、不能当可行性判据；(c) **容量—超额前沿**——把目标规模当作约束参数
   重解优化器，直接回答「装下这些钱要放弃多少超额」，分层容量区间按此分档。
3. **规模—冲击成本曲线**：把 AUM 从 0.5 亿扫到 30 亿，
       rate_i = base + eta·sigma·sqrt(participation_i)
   base = 0.15%/边（往返 0.30%），sigma = 2.5%（成分股日波动）。
   eta 是外生假设、不能由这批数据估计，所以给 0.5 / 0.75 / 1.0 三条线、
   报曲线而不是单点——这是容量结论诚不诚实的关键。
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

BASE_RATE, SIGMA = 0.0015, 0.025
ETAS = [0.5, 0.75, 1.0]
AUM_GRID = [5e7, 1e8, 2e8, 3e8, 5e8, 8e8, 1e9, 1.5e9, 2e9, 3e9]

# 因子中文名（产品要素表用；换了 config.alpha_items 后自动跟上）
FACTOR_DESC = {
    "BP": "价值(BP)", "Growth": "成长(净利/营收同比)",
    "Liquidity": "低换手", "LowVol": "低波动", "Reversal": "反转",
    "ROE": "盈利(ROE)", "Momentum": "动量", "MV": "小市值",
    "Accrual": "盈利质量(现金流/净利润)", "AssetTurn": "资产周转率",
    "GrossProf": "毛利/总资产", "ROEStab": "盈利稳定性",
    "DebtRatio": "资产负债率",
}

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _ann_stats(ret: pd.Series) -> dict:
    ret = ret.dropna()
    nav = (1 + ret).cumprod()
    ann = nav.iloc[-1] ** (12 / len(ret)) - 1
    vol = ret.std(ddof=1) * np.sqrt(12)
    return {"年化收益": ann, "年化波动": vol,
            "夏普": ann / vol if vol else np.nan,
            "最大回撤": (nav / nav.cummax() - 1).min()}


# --------------------------------------------------------------------------- #
# 1. 费率侵蚀
# --------------------------------------------------------------------------- #
def fee_analysis(gross_ret: pd.Series, bench_ret: pd.Series, cfg=CFG) -> dict:
    """扣完交易成本后，再扣管理费与托管费，比较投资者实际拿到的净收益。

    公募指数增强的费率结构就是「管理费 + 托管费」，没有业绩提成；
    这里不设高水位、不提超额，如实反映公募产品的成本结构。
    """
    from backtest import net_of_fees
    bench = bench_ret.reindex(gross_ret.index).fillna(0)
    total_fee = cfg.mgmt_fee + cfg.custody_fee
    after_fee = net_of_fees(gross_ret, cfg)     # 与 benchmark_convention 同一公式

    g = _ann_stats(gross_ret)
    n = _ann_stats(after_fee)
    table = pd.DataFrame([
        {"口径": "毛收益(仅扣交易成本)", **g},
        {"口径": f"扣管理费{cfg.mgmt_fee:.2%}+托管费{cfg.custody_fee:.2%}",
         **n},
        {"口径": "费率侵蚀合计", "年化收益": n["年化收益"] - g["年化收益"],
         "年化波动": np.nan, "夏普": n["夏普"] - g["夏普"],
         "最大回撤": np.nan},
    ])
    return {"net_ret": after_fee, "table": table,
            "total_fee": total_fee, "perf_annual": 0.0}


# --------------------------------------------------------------------------- #
# 2. 容量
# --------------------------------------------------------------------------- #
def capacity_analysis(weights: pd.DataFrame, amount_daily: pd.DataFrame,
                      cfg=CFG) -> dict:
    """容量估算：单票成交额参与率上限约束下的最大管理规模。

    AUM ≤ participation × Σ(持仓 ADV)  （组合层面）
    AUM ≤ participation × ADV_i / w_i  （单票层面，取最紧约束）
    返回每期容量序列与中位数。
    """
    # 用 20 日均成交额，避免月末单日成交的噪声
    adv_daily = amount_daily.rolling(20, min_periods=5).mean()
    adv = adv_daily.reindex(weights.index) * 1000.0        # 千元 -> 元
    rows = []
    for d in weights.index:
        w = weights.loc[d]
        held = w[w > 0]
        if held.empty or d not in adv.index:
            continue
        adv_i = adv.loc[d, held.index]
        aum_port = cfg.max_participation * adv_i.sum()
        aum_stock = cfg.max_participation * (adv_i / held).min()
        rows.append({"date": d, "组合层面AUM": aum_port,
                     "单票约束AUM": aum_stock})
    cap = pd.DataFrame(rows).set_index("date")
    return {"series": cap,
            "median_port": float(cap["组合层面AUM"].median()),
            "median_stock": float(cap["单票约束AUM"].median()),
            "p10_stock": float(cap["单票约束AUM"].quantile(0.10))}


# --------------------------------------------------------------------------- #
# 3. 规模—冲击成本曲线
# --------------------------------------------------------------------------- #
def run_scale(w: pd.DataFrame, rets: pd.DataFrame, adv: pd.DataFrame,
              aum: float, eta: float) -> dict:
    """给定规模与冲击系数，返回逐期收益、年化成本与参与率样本。"""
    wv, rv = w.fillna(0).values, rets.fillna(0).values
    av = adv.reindex(w.index).values
    T = len(wv)
    pnl = np.zeros(T)
    cost, base_c, impact_c, parts = np.zeros(T), np.zeros(T), np.zeros(T), []
    for i in range(1, T):
        trade = np.abs(wv[i] - (1 + rv[i]) * wv[i - 1])
        part = np.divide(trade * aum, av[i],
                         out=np.zeros_like(trade), where=av[i] > 0)
        parts.append(part[trade > 0])
        c_base = float(np.sum(trade * BASE_RATE))
        c_imp = float(np.sum(trade * eta * SIGMA
                             * np.sqrt(np.maximum(part, 0))))
        pnl[i] = float(np.dot(wv[i - 1], rv[i])) - c_base - c_imp
        cost[i], base_c[i], impact_c[i] = c_base + c_imp, c_base, c_imp
    ann = lambda x: float(x.sum() / (T - 1) * 12)          # noqa: E731
    return {"ret": pd.Series(pnl, index=w.index),
            "cost_annual": ann(cost),
            # 佣金（固定 0.15%/边）与冲击成本（随参与率放大的部分）分开报：
            # 佣金那一块主回测已经扣过，容量讨论关心的是**增量**的冲击部分。
            "base_annual": ann(base_c),
            "impact_annual": ann(impact_c),
            "parts": np.concatenate(parts) if parts else np.array([0.0])}


def scale_curve(weights: pd.DataFrame, rets: pd.DataFrame,
                amount_daily: pd.DataFrame, cfg=CFG) -> pd.DataFrame:
    """把 AUM 从 0.5 亿扫到 30 亿，算每个规模下的超额/IR 与成本拖累。"""
    adv = amount_daily.rolling(20, min_periods=5).mean() * 1000.0
    from backtest import performance_metrics, benchmark_returns
    bench = benchmark_returns(weights.index, cfg)["bench"]
    rows = []
    for aum in AUM_GRID:
        for eta in ETAS:
            r = run_scale(weights, rets, adv, aum, eta)
            m = performance_metrics(r["ret"], bench)
            p = r["parts"]
            rows.append({
                "规模(亿)": aum / 1e8, "eta": eta,
                "年化超额": m["年化超额"], "信息比率": m["信息比率"],
                "跟踪误差": m["跟踪误差"], "年化收益": m["年化收益"],
                "年化成本拖累": r["cost_annual"],
                "其中佣金": r["base_annual"],
                "其中冲击成本": r["impact_annual"],
                "参与率中位数": float(np.median(p)),
                "参与率p95": float(np.percentile(p, 95)),
                "成交笔数>10%占比": float((p > 0.10).mean()),
                "成交笔数>20%占比": float((p > 0.20).mean()),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 4. 产品要素
# --------------------------------------------------------------------------- #
def capacity_bands(cap: dict, scale_tbl: pd.DataFrame | None = None,
                   frontier: pd.DataFrame | None = None,
                   cfg=CFG) -> pd.DataFrame:
    """**分层容量区间**：按「规模对超额的损耗」分档，而不是按参与率反推。

    过去用「单票约束 P10 ≥ 目标规模」判可行，但优化器本身就带
    w_i ≤ 10%·ADV_i/AUM 的逐股上限，测出来的 P10 恒等于目标规模——
    判定于是变成同义反复（浮点误差还会把 10 亿判成「边缘」）。容量讨论真正
    该问的是**放弃多少超额**，所以三档改由容量—超额前沿给出：
      保守 = 年化超额损耗 ≤ 1pp 的最大规模（规模不改变产品定位）
      中枢 = 损耗 ≤ 2pp 的最大规模
      乐观 = 组合层面 ΣADV 上限（不计单票集中度，理论值、不可达）
    冲击成本（η 为外生假设）不并入上面的损耗，单独在
    product_capacity_impact.csv 与产品要素里披露。
    """
    def _max_aum(limit_pp: float) -> float | None:
        if frontier is None or "超额损耗(pp)" not in frontier:
            return None
        f = frontier[frontier["目标规模(亿)"] > 0]
        ok = f[f["超额损耗(pp)"] <= limit_pp]
        return float(ok["目标规模(亿)"].max()) if len(ok) else None

    lo, mid = _max_aum(1.0), _max_aum(2.0)
    if lo is None:            # 没有前沿表时退回单票口径（并如实标注）
        lo, lo_note = cap["p10_stock"] / 1e8, "单票约束 P10（最紧月份）"
    else:
        lo_note = "年化超额损耗 ≤1pp 的最大规模（容量—超额前沿）"
    if mid is None:
        mid, mid_note = cap["median_stock"] / 1e8, "单票约束中位数"
    else:
        mid_note = "年化超额损耗 ≤2pp 的最大规模"
    rows = [
        {"档位": "保守", "规模(亿)": lo, "口径": lo_note},
        {"档位": "中枢", "规模(亿)": mid, "口径": mid_note},
        {"档位": "目标规模", "规模(亿)": cfg.opt_aum_target / 1e8,
         "口径": "产品取值（容量与超额的平衡点）"},
        {"档位": "乐观", "规模(亿)": cap["median_port"] / 1e8,
         "口径": "组合层面 ΣADV 上限（理论值，不可达）"},
    ]
    return pd.DataFrame(rows)


def capacity_impact_summary(scale_tbl: pd.DataFrame, cfg=CFG) -> pd.DataFrame:
    """**目标规模上的冲击成本**（佣金与冲击分开报）。

    规模—冲击曲线用的是固定持仓（按目标规模建好的组合），衡量的是
    「同一套持仓在更大规模下的增量成本」；容量—超额前沿则重解优化器，
    衡量「大规模下持仓本身的稀释」。两者互补、不能相加。
    η 无法由这批数据估计，故保留 0.5 / 0.75 / 1.0 三条线。
    """
    target = cfg.opt_aum_target / 1e8
    s = scale_tbl[np.isclose(scale_tbl["规模(亿)"], target)]
    if s.empty:                       # 目标规模不在扫描网格上，取最近一档
        near = scale_tbl["规模(亿)"].sub(target).abs()
        s = scale_tbl[np.isclose(scale_tbl["规模(亿)"], near.min())]
    return pd.DataFrame([
        {"eta": float(r["eta"]), "规模(亿)": float(r["规模(亿)"]),
         "佣金拖累": float(r["其中佣金"]),
         "冲击成本拖累": float(r["其中冲击成本"]),
         "合计成本拖累": float(r["年化成本拖累"]),
         "扣冲击后超额": float(r["年化超额"]),
         "信息比率": float(r["信息比率"]),
         "参与率p95": float(r["参与率p95"])}
        for _, r in s.iterrows()])


def capacity_aum_frontier(score: pd.DataFrame, prep: dict, cfg=CFG,
                          aums=(0.0, 5e8, 1e9, 2e9, 3e9, 5e9)) -> pd.DataFrame:
    """**容量—超额前沿**：把目标规模 AUM 当作约束参数扫一遍。

    优化器看不见流动性时，纯 alpha 的解会满仓压在「高分但成交额刚过 1 亿」
    的小票上，容量被单票锁死。加入 w_i ≤ 参与率·ADV_i/AUM 的逐股上限后，
    规模越大、单票空间越小、组合越贴近基准——这就是容量与超额的取舍曲线。
    判定按**超额损耗**（相对无约束基线）分档：≤1pp 推荐、1~2pp 可用、>2pp
    不建议。不要再用「实测容量 P10 ≥ 目标」判可行：P10 本来就是约束的
    反面（上限恰好是目标规模），这条规则是同义反复，只会被浮点误差左右。
    """
    from dataclasses import replace
    from backtest import performance_metrics, benchmark_returns
    from optimizer import optimized_weights, portfolio_from_weights, effective_n

    bench = benchmark_returns(prep["dates"], cfg)["bench"]
    adv = (prep["daily"]["amount"].rolling(20, min_periods=5).mean()
           * 1000.0)                                   # 千元 -> 元
    rows = []
    for aum in aums:
        c = replace(cfg, opt_aum_target=float(aum))
        w = optimized_weights(score, prep, c.opt_lambda_te, c)
        res = portfolio_from_weights(w, prep, c)
        m = performance_metrics(res["ret"], bench)
        ex = res["ret"].sub(bench.reindex(res["ret"].index)).dropna()
        e25 = ex[ex.index.year == 2025]
        # 有多大比例的权重被流动性上限「钉住」——这是逐股上限到底 bind 不 bind
        # 的直接度量（P10 那类指标做不到）。AUM=0 时该约束关闭。
        if aum > 0:
            av = adv.reindex(index=w.index, columns=w.columns)
            ub = (cfg.max_participation * av / aum).clip(upper=c.opt_w_ub)
            pinned = float((w * (w >= ub * 0.999)
                            * (ub < c.opt_w_ub * 0.999)).sum(axis=1).mean())
        else:
            pinned = np.nan
        rows.append({
            "目标规模(亿)": aum / 1e8, "年化超额": m["年化超额"],
            "跟踪误差": m["跟踪误差"], "信息比率": m["信息比率"],
            "超额最大回撤": m["超额最大回撤"],
            "平均单边换手": float(res["turnover"].iloc[1:].mean()),
            "有效持股数": float(effective_n(w).mean()),
            "流动性上限约束的权重占比": pinned,
            "2025超额": float((1 + e25).prod() - 1) if len(e25) else np.nan,
        })
    df = pd.DataFrame(rows)
    base = float(df.loc[np.isclose(df["目标规模(亿)"], 0.0),
                        "年化超额"].iloc[0]) if (df["目标规模(亿)"] == 0).any() \
        else float(df["年化超额"].iloc[0])
    df["超额损耗(pp)"] = (base - df["年化超额"]) * 100
    loss = df["超额损耗(pp)"]
    df["判定"] = np.select(
        [df["目标规模(亿)"] <= 0, loss <= 1.0, loss <= 2.0],
        ["基线（无流动性约束）", "推荐（损耗 ≤1pp）", "可用（损耗 1~2pp）"],
        default="不建议（损耗 >2pp）")
    return df


def _convention_vals() -> dict | None:
    """读 benchmark_convention.csv，返回 {(毛/净, 价格/全收益): 行}。"""
    f = OUTPUT_DIR / "benchmark_convention.csv"
    if not f.exists():
        return None
    try:
        c = pd.read_csv(f, encoding="utf-8-sig")
    except Exception:                                       # noqa: BLE001
        return None
    out = {}
    for _, r in c.iterrows():
        k = ("毛" if str(r["收益口径"]).startswith("毛") else "净",
             "价格" if "价格" in str(r["基准口径"]) else "全收益")
        out[k] = r
    return out if len(out) == 4 else None


def _excess_note(ex: float) -> str:
    """年化超额的四格披露：毛/净 × 价格/全收益（不挑好看的报）。"""
    v = _convention_vals()
    if v is None:
        return f"{ex:+.2%}（全样本，毛收益、对中证500 价格指数；样本外见 oostrain_test.csv）"
    return (f"毛 {v[('毛', '价格')]['年化超额']:+.2%} / 净 {v[('净', '价格')]['年化超额']:+.2%}"
            f"（对价格指数）；毛 {v[('毛', '全收益')]['年化超额']:+.2%} / "
            f"净 {v[('净', '全收益')]['年化超额']:+.2%}（对全收益指数）；全样本，"
            f"样本外见 oostrain_test.csv")


def _te_note(te: float) -> str:
    """跟踪误差的披露口径。

    组合的 TE 是相对**真实**中证500 价格指数（000905，benchmark.csv，已用
    baostock 逐日核验一致）算的，不是相对流通市值加权的权重代理——代理只
    出现在跟踪优化器的目标函数里，从不进入绩效计算。这一条以前写反了，
    2026-11 修正。

    全收益口径（H00905）的 TE 相差很小（分红是低波动项），数值从
    benchmark_convention.csv 读取，两种口径一并给出。
    """
    v = _convention_vals()
    if v is None:
        return f"{te:.2%}（相对中证500 价格指数 000905）"
    return (f"{v[('毛', '价格')]['跟踪误差']:.2%}（相对中证500 价格指数 000905，"
            f"真实指数而非权重代理；对全收益指数 H00905 为 "
            f"{v[('毛', '全收益')]['跟踪误差']:.2%}）")


def product_profile(cap: dict, cfg=CFG, canon: dict | None = None,
                    scale_tbl: pd.DataFrame | None = None,
                    frontier: pd.DataFrame | None = None,
                    impact: pd.DataFrame | None = None) -> pd.DataFrame:
    """产品定位与要素（可直接写进 PPT/报告的产品章节）。"""
    bands = capacity_bands(cap, scale_tbl, frontier, cfg)
    band = lambda k: float(bands.loc[bands["档位"] == k, "规模(亿)"].iloc[0])  # noqa: E731
    lo, mid, hi = band("保守"), band("中枢"), band("乐观")

    n_eff = float(canon["effective_n"].mean()) if canon else float("nan")
    n_hold = (float((canon["weights"] > 1e-6).sum(axis=1).median())
              if canon else cfg.top_n)
    te = canon["metrics"]["跟踪误差"] if canon else float("nan")
    ex = canon["metrics"]["年化超额"] if canon else float("nan")
    kind = canon.get("construction", "optimized") if canon else "optimized"

    # 容量叙述：目标规模上的「约束损耗」与「冲击成本」分开报，二者口径不同、
    # 不能相加（前者重解优化器，后者固定持仓只加成本）。
    target = cfg.opt_aum_target / 1e8
    loss_t = np.nan
    if frontier is not None and "超额损耗(pp)" in frontier:
        s = frontier[np.isclose(frontier["目标规模(亿)"], target)]
        if len(s):
            loss_t = float(s["超额损耗(pp)"].iloc[0])
    imp = {}
    if impact is not None and len(impact):
        imp = {float(r["eta"]): float(r["冲击成本拖累"])
               for _, r in impact.iterrows()}
    if kind == "optimized" and loss_t == loss_t and imp:
        # imp 是年化比例（0.0185），此处折成 pp 与 超额损耗(pp) 同口径
        cap_note = (
            f"目标规模 {target:.0f} 亿：单票 10% 参与率约束带来的超额损耗 "
            f"{loss_t:.2f}pp，外生冲击成本（η=1）约 {imp.get(1.0, np.nan)*100:.2f}pp、"
            f"（η=0.5）约 {imp.get(0.5, np.nan)*100:.2f}pp。"
            f"超额损耗 ≤1pp 的规模上限 {lo:.0f} 亿、≤2pp 为 {mid:.0f} 亿；"
            f"组合层面 {hi:.0f} 亿是理论值（不计单票集中度，不可达）")
    elif imp:
        # 分层抽样无 AUM 依赖的逐股权重上限，容量直接由「等权 n 只、单票不超
        # ADV 的 10%」决定，即产品口径下的真实容量，不需要重解优化器。
        cap_note = (
            f"等权 {cfg.top_n} 只，容量由单票日均成交额约束决定：中位 "
            f"{cap['median_stock']/1e8:.0f} 亿、保守（最紧月份）"
            f"{cap['p10_stock']/1e8:.0f} 亿。外生冲击成本（η=1）约 "
            f"{imp.get(1.0, np.nan)*100:.2f}pp、（η=0.5）约 "
            f"{imp.get(0.5, np.nan)*100:.2f}pp。"
            f"（容量—超额前沿 product_capacity_frontier.csv 属研究模型口径，"
            f"不适用于本构造）")
    else:
        cap_note = (f"目标规模 {target:.0f} 亿；超额损耗 ≤1pp 的规模上限 "
                    f"{lo:.0f} 亿、≤2pp 为 {mid:.0f} 亿；组合层面 {hi:.0f} 亿"
                    f"为理论值（不计单票集中度，不可达）")

    return pd.DataFrame([
        ("产品形态", "公募指数增强（相对收益）"),
        ("对标基准", "中证500 指数（000905）"),
        ("业绩比较基准", "中证500 指数收益率 × 95% + 银行活期存款利率 × 5%"),
        ("股票池", "满足流动性门槛的中证500 成分股"),
        ("策略核心", "+".join(FACTOR_DESC.get(k, k) for k in cfg.alpha_items)
         + "，经行业与市值中性化后 rank 合成"),
        ("选股方式",
         (f"行业分层等比例抽样：每期行业名额对齐基准行业权重，行业内按综合"
          f"因子分数取前 n_s 只等权（共 {cfg.top_n} 只）")
         if kind == "stratified" else
         (f"行业内跟踪优化（λ={cfg.opt_lambda_te:g}）：最大化 alpha、"
          f"惩罚相对指数权重的偏离；单票 ≤ {cfg.opt_w_ub:.0%}，"
          f"且 ≤ {cfg.max_participation:.0%}×日均成交额/{target:.0f}亿")),
        ("持仓数量", f"有效持股 {n_eff:.0f} 只（名义约 {n_hold:.0f} 只）"),
        ("行业约束",
         "行业名额按基准行业权重分配，行业主动偏离仅剩取整残差"
         if kind == "stratified" else
         "行业预算锁定基准权重，主动偏离 0（严于公募 ±2% 上限）"),
        ("流动性门槛", f"20 日均成交额 ≥ {cfg.min_adv*1000/1e8:.1f} 亿元"
                    "（容量约束的第一性条件）"),
        ("换手控制",
         (f"无显式换手约束（朴素分层抽样）；实测月均单边换手 "
          f"{canon['turnover'].iloc[1:].mean():.1%}") if kind == "stratified"
         else (f"单边换手上限 {cfg.opt_turnover_cap:.0%}/月；"
               f"实测月均 {canon['turnover'].iloc[1:].mean():.1%}") if canon
         else f"单边换手上限 {cfg.opt_turnover_cap:.0%}/月"),
        ("风险控制", "行业中性化 + 市值中性化 + 行业预算锁定；不做空、不用股指期货、不择时"),
        ("跟踪误差(实测)", _te_note(te)),
        ("年化超额(实测)", _excess_note(ex)),
        ("考核重心", "年化超额(Alpha)、信息比率、超额最大回撤、跟踪误差"),
        ("管理费", f"{cfg.mgmt_fee*100:.1f}%/年"),
        ("托管费", f"{cfg.custody_fee*100:.2f}%/年"),
        ("业绩提成", "不收取（公募产品口径）"),
        ("容量(分层)", cap_note),
        ("目标客户", "希望在 beta 之上获取稳定超额、能承受 3%~8% 跟踪误差的投资者"),
    ], columns=["要素", "内容"])


def make_plots(cap: dict, scale_tbl: pd.DataFrame, cfg=CFG) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    (cap["series"] / 1e8).rename(columns={
        "单票约束AUM": "单票约束", "组合层面AUM": "组合层面"}).plot(ax=ax, lw=1.5)
    ax.set_title("容量估算：单票参与率 10% 约束下的最大管理规模")
    ax.set_ylabel("亿元")
    ax.grid(ls=":")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "product_capacity.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for eta, style in zip(ETAS, ["-", "--", "-."]):
        s = scale_tbl[scale_tbl["eta"] == eta]
        ax.plot(s["规模(亿)"], s["信息比率"], style, marker="o", ms=3.5,
                label=f"η = {eta}")
    ax.set_xlabel("管理规模（亿元）")
    ax.set_ylabel("信息比率（相对中证500）")
    ax.set_title(f"规模对超额性价比的侵蚀（{cap.get('构造', '主模型')}）")
    ax.grid(ls=":", alpha=0.6)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "product_scale_curve.png", dpi=160,
                bbox_inches="tight")
    plt.close(fig)


def run_product(prep: dict, bt: dict, cfg=CFG) -> dict:
    """完整产品要素分析。消费 bt["canonical"]（单一事实来源）。"""
    canon = bt.get("canonical")
    if canon is None:
        from optimizer import canonical_portfolio
        canon = canonical_portfolio(prep, cfg)
    bench = bt["bench"]["bench"]
    fees = fee_analysis(canon["ret"], bench, cfg)
    cap = capacity_analysis(canon["weights"], prep["daily"]["amount"], cfg)
    scale_tbl = scale_curve(canon["weights"], prep["returns"],
                            prep["daily"]["amount"], cfg)
    kind = canon.get("construction", "optimized")
    # 前沿要重解 6 次优化器，属**研究模型**口径（容量—超额前沿只在 QP 里
    # 才有意义）；分层抽样的容量由等权单票 ADV 约束直接给出，不消费它。
    frontier = capacity_aum_frontier(canon["score"], prep, cfg)
    bands = capacity_bands(cap, scale_tbl,
                           None if kind == "stratified" else frontier, cfg)
    cap["构造"] = canon.get("name", "主模型")
    impact = capacity_impact_summary(scale_tbl, cfg)
    profile = product_profile(cap, cfg, canon=canon, scale_tbl=scale_tbl,
                              frontier=frontier, impact=impact)

    fees["table"].to_csv(OUTPUT_DIR / "product_fees.csv", index=False,
                         encoding="utf-8-sig")
    cap["series"].to_csv(OUTPUT_DIR / "product_capacity.csv",
                         encoding="utf-8-sig")
    scale_tbl.to_csv(OUTPUT_DIR / "product_scale.csv", index=False,
                     encoding="utf-8-sig")
    impact.to_csv(OUTPUT_DIR / "product_capacity_impact.csv", index=False,
                  encoding="utf-8-sig")
    bands.to_csv(OUTPUT_DIR / "product_capacity_bands.csv", index=False,
                 encoding="utf-8-sig")
    profile.to_csv(OUTPUT_DIR / "product_profile.csv", index=False,
                   encoding="utf-8-sig")
    frontier.to_csv(OUTPUT_DIR / "product_capacity_frontier.csv", index=False,
                    encoding="utf-8-sig")
    make_plots(cap, scale_tbl, cfg)

    print("\n费率侵蚀：")
    print(fees["table"].round(4).to_string(index=False))
    print("\n分层容量：")
    print(bands.round(2).to_string(index=False))
    print("\n目标规模上的冲击成本（佣金与冲击分开）：")
    print(impact.round(4).to_string(index=False))
    print("\n容量—超额前沿（目标规模作为约束参数）：")
    print(frontier.round(4).to_string(index=False))
    print("\n规模—超额性价比（η=1.0）：")
    show = scale_tbl[scale_tbl.eta == 1.0].set_index("规模(亿)")
    print(show[["年化超额", "信息比率", "年化成本拖累", "其中佣金", "其中冲击成本",
                "参与率中位数", "参与率p95", "成交笔数>10%占比"]].round(4).to_string())
    print("\n产品要素：")
    print(profile.to_string(index=False))
    return {"fees": fees, "capacity": cap, "scale": scale_tbl,
            "bands": bands, "profile": profile, "frontier": frontier,
            "impact": impact}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from factors import prepare
    from backtest import run_backtest
    p = prepare()
    run_product(p, run_backtest(p))

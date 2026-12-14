# -*- coding: utf-8 -*-
"""构造层：公募中证500 指增的组合怎么拼。

对公募指增而言，构造层要回答三个问题，而不是「怎么把夏普堆上去」：

1. **持股数 n 取多少？** 持股越少，超额弹性越大，但跟踪误差、个股风险、
   容量约束都越紧。这是指增产品最核心的一个权衡。
2. **缓冲带要不要开？** 指增的换手直接吃超额，缓冲带能在几乎不损超额的前提下
   把换手压下来。
3. **中性化到底有没有用？** 行业/市值中性化之后，组合相对指数的行业偏离
   应该收敛到几个百分点以内——这是风控合格的证据，不是装饰。
4. **流动性门槛定在哪？** 这是产品能否装下几十亿的第一性约束：
   等权 n 只时容量 ≈ 0.1 × n × 持仓最小那只的日均成交额。门槛抬上去
   容量线性打开，但选股域变窄、超额变薄。

输出：construction_n.csv / construction_buffer.csv /
      construction_exposure.csv / construction_liquidity.csv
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

from config import CFG, OUTPUT_DIR, ROOT                          # noqa: E402
sys.path.insert(0, str(ROOT))

from utils.utils import _industry_on_date                     # noqa: E402
from industry import industry_snapshot                            # noqa: E402
from backtest import (rank_composite, portfolio_backtest,         # noqa: E402
                      performance_metrics, benchmark_returns)
from product import capacity_analysis                             # noqa: E402
from optimizer import (optimized_weights, portfolio_from_weights,  # noqa: E402
                       effective_n, industry_active_deviation,
                       benchmark_weights, canonical_portfolio)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

N_LIST = [100, 150, 200, 250, 300]
LIQ_GRID = [0.0, 0.5, 1.0, 1.5, 2.0]      # 20 日均成交额门槛（亿元）


def _row(ret: pd.Series, bench: pd.Series, turnover: pd.Series,
         weights: pd.DataFrame, prep: dict, name: str, cfg=CFG) -> dict:
    m = performance_metrics(ret, bench)
    cap = capacity_analysis(weights, prep["daily"]["amount"], cfg)
    return {
        "构造": name,
        "年化超额": m["年化超额"], "信息比率": m["信息比率"],
        "跟踪误差": m["跟踪误差"], "超额最大回撤": m["超额最大回撤"],
        "月度胜率": m["月度胜率"], "夏普比率": m["夏普比率"],
        "最大回撤": m["最大回撤"],
        "月均换手": turnover.iloc[1:].mean(),
        "容量(亿)": min(cap["median_port"], cap["median_stock"]) / 1e8,
    }


# --------------------------------------------------------------------------- #
# 1. 持股数 n 的权衡
# --------------------------------------------------------------------------- #
def holdings_sweep(prep: dict, cfg=CFG) -> pd.DataFrame:
    f, returns, dates = prep["factors"], prep["returns"], prep["dates"]
    bench = benchmark_returns(dates, cfg)["bench"]
    score = rank_composite(f, cfg.alpha_items, cfg.alpha_signs, cfg.alpha_weights)

    rows = []
    for n in N_LIST:
        buy, sell = int(round(0.8 * n)), int(round(1.3 * n))
        res = portfolio_backtest(score, returns, dates, f"n={n}", cfg,
                                 top_n=n, use_buffer=True,
                                 buy_rank=buy, sell_rank=sell)
        rows.append(_row(res["ret"], bench, res["turnover"], res["weights"],
                         prep, f"{n} 只", cfg))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "construction_n.csv", index=False,
               encoding="utf-8-sig")
    print("\n1. 持股数权衡（超额/IR/TE/容量 均相对中证500）")
    print(tbl.set_index("构造").round(4).to_string())
    return tbl


# --------------------------------------------------------------------------- #
# 2. 缓冲带效果
# --------------------------------------------------------------------------- #
def buffer_effect(prep: dict, cfg=CFG) -> pd.DataFrame:
    f, returns, dates = prep["factors"], prep["returns"], prep["dates"]
    bench = benchmark_returns(dates, cfg)["bench"]
    score = rank_composite(f, cfg.alpha_items, cfg.alpha_signs, cfg.alpha_weights)

    rows = []
    for use in [False, True]:
        res = portfolio_backtest(score, returns, dates,
                                 "开启缓冲带" if use else "关闭缓冲带",
                                 cfg, use_buffer=use)
        rows.append(_row(res["ret"], bench, res["turnover"], res["weights"],
                         prep, "开启缓冲带" if use else "关闭缓冲带", cfg))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "construction_buffer.csv", index=False,
               encoding="utf-8-sig")
    print("\n2. 缓冲带效果")
    print(tbl.set_index("构造").round(4).to_string())
    return tbl


# --------------------------------------------------------------------------- #
# 3. 行业 / 市值暴露检查
# --------------------------------------------------------------------------- #
def exposure_check(prep: dict, weights: pd.DataFrame, cfg=CFG) -> dict:
    """组合相对成分池的行业偏离与市值暴露。

    我们没有中证500 的真实历史权重，用两种可复现的**指数代理**：
      - 成分池**等权**：与等权组合口径一致，衡量选股带来的行业偏离
      - 成分池**市值加权**：更接近中证500 实际的自由流通市值加权编制
    两种口径并列，读者可以看出偏离有多少来自「选股」、多少来自「等权配权」。

    行业中性化若生效，组合的行业权重应当贴着池内分布，最大偏离几个百分点。
    """
    ind_all = industry_snapshot(cfg.industries)
    dates = weights.index
    cols = weights.columns

    max_dev, mean_abs, size_pct = [], [], []
    max_dev_cw, mean_abs_cw = [], []
    for d in dates:
        w = weights.loc[d]
        held = w[w > 0]
        if held.empty:
            continue
        ind = _industry_on_date(ind_all, d)[cfg.industries]
        ind = ind.reindex(cols)

        port = held.groupby(ind.reindex(held.index)).sum()
        pool = prep["valid"].loc[d]
        pool = pool[pool].index

        # 代理 1：成分池等权
        bench_w = pd.Series(1.0 / len(pool), index=pool)
        uni = bench_w.groupby(ind.reindex(pool)).sum()
        both = pd.concat({"port": port, "uni": uni}, axis=1).fillna(0)
        dev = both["port"] - both["uni"]
        max_dev.append(dev.abs().max())
        mean_abs.append(dev.abs().mean())

        # 代理 2：成分池自由流通市值加权
        mvw = prep["daily"]["circ_mv"].loc[d].reindex(pool)
        mvw = mvw.where(mvw > 0)
        if mvw.notna().sum() > 10:
            mvw = mvw / mvw.sum()
            uni_cw = mvw.groupby(ind.reindex(pool)).sum()
            both_cw = pd.concat({"port": port, "uni": uni_cw},
                                axis=1).fillna(0)
            dev_cw = both_cw["port"] - both_cw["uni"]
            max_dev_cw.append(dev_cw.abs().max())
            mean_abs_cw.append(dev_cw.abs().mean())

        # 持仓市值分位（0.5 = 池内中位，越小越偏小盘）
        mv_rank = prep["factors"]["MV"].loc[d]
        if mv_rank.notna().sum() > 10:
            pct = mv_rank.rank(pct=True)
            size_pct.append(float((pct.reindex(held.index) * held).sum()))

    out = {
        "行业最大偏离-等权代理(中位)": float(np.median(max_dev)),
        "行业最大偏离-等权代理(95%分位)": float(np.percentile(max_dev, 95)),
        "行业平均绝对偏离-等权代理": float(np.mean(mean_abs)),
        "行业最大偏离-市值加权代理(中位)":
            float(np.median(max_dev_cw)) if max_dev_cw else np.nan,
        "行业平均绝对偏离-市值加权代理":
            float(np.mean(mean_abs_cw)) if mean_abs_cw else np.nan,
        "持仓市值分位(中位)": float(np.median(size_pct)) if size_pct else np.nan,
    }
    tbl = pd.DataFrame([
        {"指标": k, "取值": v} for k, v in out.items()
    ])
    tbl.to_csv(OUTPUT_DIR / "construction_exposure.csv", index=False,
               encoding="utf-8-sig")
    print("\n3. 中性化后的行业/市值暴露（相对成分池）")
    print(f"   [等权代理] 行业最大偏离中位 {out['行业最大偏离-等权代理(中位)']:.2%}，"
          f"95% 分位 {out['行业最大偏离-等权代理(95%分位)']:.2%}，"
          f"平均绝对偏离 {out['行业平均绝对偏离-等权代理']:.2%}")
    print(f"   [市值加权代理] 行业最大偏离中位 "
          f"{out['行业最大偏离-市值加权代理(中位)']:.2%}，"
          f"平均绝对偏离 {out['行业平均绝对偏离-市值加权代理']:.2%}")
    print(f"   持仓市值加权分位 {out['持仓市值分位(中位)']:.2%}"
          f"（50% = 池内中位，越接近 50% 说明市值越中性）")
    return out


# --------------------------------------------------------------------------- #
# 2b. 行业分层等比例抽样（Stratified Sampling）
# --------------------------------------------------------------------------- #
def _allocate(weights: pd.Series, n: int, sizes: pd.Series) -> pd.Series:
    """按行业基准权重做最大余数名额分配，行业上限 = 该行业可选股票数。"""
    w = weights.to_numpy(float)
    s = sizes.to_numpy(int)
    raw = w * n
    alloc = np.minimum(np.floor(raw).astype(int), s)
    alloc = np.where((s > 0) & (w > 0), np.maximum(alloc, 1), 0)
    # 削减超额名额（从未分配最少、权重最低的行业开始）
    while alloc.sum() > n:
        cand = [i for i in range(len(alloc)) if alloc[i] > 1]
        if not cand:
            break
        i = min(cand, key=lambda j: (raw[j] - alloc[j]))
        alloc[i] -= 1
    # 补齐缺口（给相对基准权重最欠配的行业）
    while alloc.sum() < n:
        cand = [i for i in range(len(alloc)) if alloc[i] < s[i]]
        if not cand:
            break
        i = max(cand, key=lambda j: (raw[j] - alloc[j]))
        alloc[i] += 1
    return pd.Series(alloc, index=weights.index)


def stratified_sample(score: pd.DataFrame, n: int, prep: dict,
                      cfg=CFG, mv_gamma: float = 0.0) -> pd.DataFrame:
    """行业分层等比例抽样：行业名额对齐基准行业权重，组内取分数前 n_s 只。

    与「全池取前 N」相比，它把行业暴露钉在基准上；与优化器相比，它在行业内
    等权、不考虑个股跟踪偏离。它是 A（等权 top-N）与 C（跟踪优化）之间的
    中间档，用来分离「行业配置」与「行业内选股」两项贡献。

    `mv_gamma`（β 消融用）：组内不再等权，而是按 **流通市值^γ** 分配该行业的
    预算（γ=0 退化为等权，即主模型）。γ>0 让组内权重向大票倾斜，用来回答
    「行业内低配大票造成的系统 β<1，能不能靠调组内权重补回来、代价是多少」。
    注意：名额（选哪几只）不变，只改组内权重——这样消融的只有一件事。
    """
    dates = prep["dates"]
    cols = score.columns
    wb_all = benchmark_weights(prep, dates, cfg)
    ind_all = industry_snapshot(cfg.industries)
    out = np.zeros((len(dates), len(cols)))
    # 组内权重用的原始规模：prep["raw"]["MV"] = ln(流通市值)，未标准化
    lnmv_all = prep["raw"]["MV"].reindex(index=dates, columns=cols)

    pos = {c: j for j, c in enumerate(cols)}
    for i, d in enumerate(dates):
        s = score.loc[d].reindex(cols)
        wb = wb_all.loc[d, cols]
        # 行业基准权重用**全合格池**（不限于有分数者），否则早年覆盖不足会
        # 让行业预算被错误地重新归一，行业偏离反而变大。
        okb = wb.notna() & (wb > 0)
        if okb.sum() < cfg.opt_min_names:
            continue
        codes = cols[np.flatnonzero(okb.to_numpy())]
        sec = (_industry_on_date(ind_all, d)[cfg.industries]
               .reindex(codes).fillna("UNK"))
        wb_s = pd.Series(wb.reindex(codes).to_numpy(), index=codes) \
            .groupby(sec).sum()
        # 各行业**可买**（有分数）的股票数，作为名额上限
        tradable = s.reindex(codes).notna()
        sizes = tradable.groupby(sec).sum().reindex(wb_s.index).fillna(0)
        quota = _allocate(wb_s, min(n, int(sizes.sum())), sizes.astype(int))

        chosen, by_ind = [], {}
        for name, cnt in quota.items():
            if cnt <= 0:
                continue
            members = sec.index[(sec == name) & tradable.to_numpy()]
            top = s.reindex(members).nlargest(int(cnt)).index
            chosen.extend(top)
            by_ind[name] = list(top)
        if not chosen:
            continue
        # 行业预算按**实际选入只数**归一，保证整行权重和为 1（名额可能有零头）
        budget = {k: len(v) / len(chosen) for k, v in by_ind.items()}
        row = np.zeros(len(cols))
        idx = [pos[c] for c in chosen]
        if mv_gamma <= 0:
            row[idx] = 1.0 / len(chosen)
        else:
            # 组内按 流通市值^γ 分配行业预算；缺市值者权重为 0，若整组都缺
            # 则退回等权（只影响极少数早年样本，不会把预算凭空扔掉）。
            lnmv = lnmv_all.loc[d].reindex(chosen)
            size_w = np.exp(mv_gamma * lnmv.to_numpy())
            size_w = np.where(np.isfinite(size_w) & (lnmv.to_numpy() > 0), size_w, 0.0)
            sec_chosen = sec.reindex(chosen)
            w_row = np.zeros(len(chosen))
            for name, b in budget.items():
                m = (sec_chosen == name).to_numpy()
                if not m.any():
                    continue
                tot = size_w[m].sum()
                w_row[m] = b * (size_w[m] / tot if tot > 0 else 1.0 / m.sum())
            row[idx] = w_row
        out[i] = row

    return pd.DataFrame(out, index=dates, columns=cols)


# --------------------------------------------------------------------------- #
# 2c. 三级构造消融：A 等权 top-N → B 行业分层 → C 跟踪优化
# --------------------------------------------------------------------------- #
def _weights_row(name: str, w: pd.DataFrame, prep: dict, cfg=CFG) -> dict:
    from optimizer import portfolio_from_weights as _pfw
    res = _pfw(w, prep, cfg)
    bench = benchmark_returns(prep["dates"], cfg)["bench"]
    m = performance_metrics(res["ret"], bench)
    dev = industry_active_deviation(w, prep, cfg)
    cap = capacity_analysis(w, prep["daily"]["amount"], cfg)
    mv = prep["factors"]["MV"].reindex(index=w.index, columns=w.columns).fillna(0)
    size_expo = (w * mv).sum(axis=1)
    # 对基准 β：行业内等权会系统性低配行业大票，这是 B 构造牛市跑输的机制，
    # 消融表里必须直接看得到。
    pair = pd.concat([res["ret"].rename("p"), bench.rename("b")], axis=1).dropna()
    beta = float(pair["p"].cov(pair["b"]) / pair["b"].var()) if len(pair) > 3 else np.nan
    return {
        "构造": name,
        "年化超额": m["年化超额"], "信息比率": m["信息比率"],
        "跟踪误差": m["跟踪误差"], "超额最大回撤": m["超额最大回撤"],
        "月度胜率": m["月度胜率"],
        "月均换手": float(res["turnover"].iloc[1:].mean()),
        "有效持股数": float(effective_n(w).mean()),
        "持股数(中位)": float((w > 1e-6).sum(axis=1).median()),
        "行业最大偏离(中位)": float(dev["行业最大偏离"].median()),
        "市值暴露(MV z)": float(size_expo.median()),
        "β(对基准)": beta,
        "容量(亿)": min(cap["median_port"], cap["median_stock"]) / 1e8,
    }


def construction_ablation(prep: dict, cfg=CFG) -> pd.DataFrame:
    """同一套 alpha 分数下，三种构造方式的并列对比。

    A 等权 top-N：传统做法，隐含小盘 tilt；
    B 行业分层抽样：行业钉基准、行业内等权；
    C 跟踪优化：行业内按 alpha 倾斜，单票≤2%，行业偏离 0。
    """
    f, returns, dates = prep["factors"], prep["returns"], prep["dates"]
    score = rank_composite(f, cfg.alpha_items, cfg.alpha_signs, cfg.alpha_weights)

    res_a = portfolio_backtest(score, returns, dates, "A", cfg,
                               top_n=cfg.top_n,
                               buy_rank=cfg.buffer_buy, sell_rank=cfg.buffer_sell)
    w_b = stratified_sample(score, cfg.top_n, prep, cfg)
    w_c = optimized_weights(score, prep, cfg.opt_lambda_te, cfg)

    tbl = pd.DataFrame([
        _weights_row(f"A 等权 top-{cfg.top_n}", res_a["weights"], prep, cfg),
        _weights_row("B 行业分层抽样", w_b, prep, cfg),
        _weights_row(f"C 跟踪优化(λ={cfg.opt_lambda_te:g})", w_c, prep, cfg),
    ])
    tbl.to_csv(OUTPUT_DIR / "construction_ablation.csv", index=False,
               encoding="utf-8-sig")
    print("\n2. 三级构造消融（同一多因子分数，均相对中证500）")
    print(tbl.round(4).to_string(index=False))
    return tbl


def stratified_n_sweep(prep: dict, cfg=CFG) -> pd.DataFrame:
    """**在主模型构造（B）下**改持股数 n：n ∈ N_LIST。

    `holdings_sweep` 扫的是 A（全池等权 top-N + 缓冲带），股票池按分数一刀切，
    行业暴露不受控；产品用的是 B，行业名额钉在基准上。两者对 n 的敏感度
    不一定一样——B 的行业名额不能低于行业个数（约 30），n 太小会让配额
    分配失真。这里把 B 自己的 n 曲线补上，主模型的 n=250 才有依据。
    """
    dates = prep["dates"]
    score = rank_composite(prep["factors"], cfg.alpha_items,
                           cfg.alpha_signs, cfg.alpha_weights)
    bench = benchmark_returns(dates, cfg)["bench"]

    def _slice_metrics(w):
        """训练/测试期的超额与 IR（n 的选择规则按训练期判定）。"""
        res = portfolio_from_weights(w, prep, cfg)
        r = pd.Series(res["ret"], index=dates)
        out = {}
        for tag, msk in (("训练", r.index.year <= 2022),
                         ("测试", r.index.year > 2022)):
            m = performance_metrics(r[msk], bench)
            out[f"{tag}超额"] = m["年化超额"]
            out[f"{tag}TE"] = m["跟踪误差"]
            out[f"{tag}IR"] = m["信息比率"]
        return out

    rows = []
    for n in N_LIST:
        w = stratified_sample(score, n, prep, cfg)
        rows.append({**_weights_row(f"B·n={n}", w, prep, cfg), **_slice_metrics(w)})
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "construction_stratified_n.csv", index=False,
               encoding="utf-8-sig")
    print("\n2b. 主模型构造（B）下的持股数 n")
    print(tbl.round(4).to_string(index=False))
    return tbl


def stratified_mv_gamma(prep: dict, cfg=CFG) -> pd.DataFrame:
    """B 构造的**行业内权重**消融：权重 ∝ 流通市值^γ，γ ∈ {0, 0.25, 0.5}。

    γ=0（主模型）：行业内等权 → 系统性地低配行业内大票，组合对指数 β<1，
                   单边牛市跑不赢（2025 年 −4.87% 的机制就在这）。
    γ>0：行业内权重向大票倾斜，β 被拉回 1，代价是行业内的市值中性化失效、
         小盘 alpha 被稀释。
    名额（选哪几只）固定不变，**只改组内权重**，把「选股」与「配权」分开。
    """
    score = rank_composite(prep["factors"], cfg.alpha_items,
                           cfg.alpha_signs, cfg.alpha_weights)

    rows = []
    for g in (0.0, 0.25, 0.5):
        w = stratified_sample(score, cfg.top_n, prep, cfg, mv_gamma=g)
        row = _weights_row(f"B·MV^{g:g}", w, prep, cfg)
        rows.append(row)
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "construction_stratified_mv.csv", index=False,
               encoding="utf-8-sig")
    print("\n2c. B 构造的行业内权重消融（w ∝ 流通市值^γ；γ=0 即主模型）")
    print(tbl.round(4).to_string(index=False))
    return tbl


def optimizer_factor_ablation(prep: dict, cfg=CFG) -> pd.DataFrame:
    """**同一跟踪优化构造**下的因子消融。

    `construction_ablation` 固定因子、换构造（等权 / 分层抽样 / 跟踪优化）；
    这张表反过来：固定构造（同一个 QP、同一组 λ/AUM/换手约束），换因子。
    两轴分开，才不会把「主模型超额低于等权基模」误读成模型退化——
    那是构造约束的代价，不是因子变差。

    三行分别是：BP 未中性化 → BP 中性化 → BP+Growth 中性化，
    中性化与多因子的增量在**产品约束之下**各自多大，一目了然。
    """
    from backtest import composite_scores
    sc = composite_scores(prep, cfg)
    bench = benchmark_returns(prep["dates"], cfg)["bench"]
    labels = [("baseline", "优化构造 · BP 未中性化"),
              ("neutral", "优化构造 · BP 中性化"),
              ("research", f"优化构造 · {'+'.join(cfg.alpha_items)} 中性化")]
    rows = []
    for key, label in labels:
        w = optimized_weights(sc[key], prep, cfg.opt_lambda_te, cfg)
        res = portfolio_from_weights(w, prep, cfg)
        r = pd.Series(res["ret"], index=prep["dates"])
        m = performance_metrics(r, bench)
        rows.append({"模型": label,
                     "年化超额": m["年化超额"], "信息比率": m["信息比率"],
                     "超额最大回撤": m["超额最大回撤"],
                     "跟踪误差": m["跟踪误差"],
                     "月度胜率": m["月度胜率"],
                     "年化收益": m["年化收益"],
                     "月均换手率": float(res["turnover"].iloc[1:].mean())})
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "construction_optimizer_ablation.csv",
               index=False, encoding="utf-8-sig")
    print("\n2b. 同一跟踪优化构造下的因子消融（固定构造、换因子，相对中证500）")
    print(tbl.round(4).to_string(index=False))
    return tbl


def turnover_sensitivity(prep: dict, cfg=CFG) -> pd.DataFrame:
    """换手上限的取舍：毛超额、冲击成本、**净超额**三条曲线。

    主模型的 TE 落在 3%~8% 区间下半段，自然会问「是不是换手框太紧」。
    只看毛超额会得出「越放越赚」的假象——放宽的收益是靠更高的交易强度买来的，
    而冲击成本随交易强度超线性上升。所以这张表同时给出：

        冲击成本(单边, 占组合净值) = η · σ_daily · sqrt(Q / ADV)，Q = |Δw|·AUM

    平方根律是业界标准形式（Almgren 等），η 取 0.5 / 1.0 两档覆盖乐观—保守；
    与 calc_nav 已扣的固定费率分开计，不重复。参与率按 20% 封顶（与容量口径一致）。

    **产品取哪个上限由预先写明的规则决定**：在给定 AUM 下净超额最大的那一档，
    且 η=0.5 与 η=1.0 结论必须一致（稳健性要求），否则维持 a priori 的 20%。
    规则先于结果写出，不按结果反挑。
    """
    from dataclasses import replace
    from backtest import composite_scores
    sc = composite_scores(prep, cfg)["research"]
    bench = benchmark_returns(prep["dates"], cfg)["bench"]
    dates, daily, price = prep["dates"], prep["daily"], prep["price"]
    # amount 面板是「千元」口径，AUM 是「元」——必须换算成同一单位，否则参与率
    # Q/ADV 被放大 1000 倍、几乎全部顶到 20% 封顶，冲击成本高估约 4 倍。
    # optimizer.py 的流动性上限与 product.py 的容量测算都乘了这一步，此处对齐。
    adv = (daily["amount"].rolling(cfg.opt_adv_window, min_periods=5)
           .mean().reindex(dates) * 1000.0)
    sigma = (price.pct_change(fill_method=None)
             .rolling(60, min_periods=20).std().reindex(dates))
    aum = cfg.opt_aum_target

    rows = []
    for cap in (0.10, 0.15, 0.20, 0.30, 0.40, 0.60):
        c = replace(cfg, opt_turnover_cap=cap)
        w = optimized_weights(sc, prep, c.opt_lambda_te, c)
        res = portfolio_from_weights(w, prep, c)
        r = pd.Series(res["ret"], index=dates)
        m = performance_metrics(r, bench)
        dw = w.diff().abs()                       # 单边换手
        part = ((dw * aum) / adv.reindex(columns=w.columns)).clip(0.0, 0.20)
        sg = sigma.reindex(columns=w.columns)
        imp = {e: float((e * sg * np.sqrt(part) * dw)
                        .sum(axis=1).iloc[1:].mean() * 12) for e in (0.5, 1.0)}
        rows.append({"单边换手上限": f"{cap:.0%}",
                     "年化超额(毛)": m["年化超额"],
                     "信息比率": m["信息比率"],
                     "跟踪误差": m["跟踪误差"],
                     "超额最大回撤": m["超额最大回撤"],
                     "月度胜率": m["月度胜率"],
                     "月均换手": float(res["turnover"].iloc[1:].mean()),
                     "冲击成本(η=0.5)": imp[0.5],
                     "净超额(η=0.5)": m["年化超额"] - imp[0.5],
                     "冲击成本(η=1.0)": imp[1.0],
                     "净超额(η=1.0)": m["年化超额"] - imp[1.0]})
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "construction_turnover.csv", index=False,
               encoding="utf-8-sig")
    print("\n2c. 换手上限敏感性：毛超额 / 冲击成本 / 净超额（主模型因子集，AUM=10亿）")
    print(tbl.round(4).to_string(index=False))
    return tbl


def liquidity_sweep(prep: dict, cfg=CFG) -> pd.DataFrame:
    """流动性门槛的取舍：超额 ↔ 容量。

    这是公募指增产品设计里最关键、也最容易被回避的一张表。
    等权 n 只时，单票参与率 10% 对应的管理规模
        AUM ≤ 0.1 × 持股数 × 持仓中最小那只的日均成交额
    所以「容量」几乎等于「流动性门槛 × 持股数」。门槛抬上去，容量线性打开，
    但选股域变窄、超额变薄。产品该定在哪个点，答案是这张表，不是口号。

    **口径（重要）**：中性化的截面均值/回归是在「合格池」上做的，所以股票池
    一变，所有股票的因子 z 值都会跟着变。为了让「1 亿/250 只」这一格与主回测
    逐项一致：
      - 门槛 ≥ cfg.min_adv 的行 **直接用主回测的 prep**（只再叠加更高的门槛）；
      - 门槛 < cfg.min_adv 的行必须重算一份 min_adv=0 的因子（扩展池）。
    两类行的「口径」列分别标注，跨口径的水平值不完全可比，看斜率而非绝对值。
    """
    from dataclasses import replace
    from factors import prepare as _prepare

    min_adv_yi = cfg.min_adv * 1000.0 / 1e8          # 千元 -> 亿元
    wide_needed = any(x < min_adv_yi for x in LIQ_GRID)
    wide = _prepare(replace(cfg, min_adv=0.0)) if wide_needed else None
    bench = benchmark_returns(prep["dates"], cfg)["bench"]

    rows = []
    for floor_yi in LIQ_GRID:
        base = wide if floor_yi < min_adv_yi else prep
        f, returns, dates = base["factors"], base["returns"], base["dates"]
        score = rank_composite(f, cfg.alpha_items, cfg.alpha_signs,
                               cfg.alpha_weights)
        adv = base["daily"]["amount"].rolling(20, min_periods=10).mean()
        floor = floor_yi * 1e8 / 1000.0                     # 千元
        # 口径必须与 build_valid_mask 一致：除了 ADV 门槛，还要满足可交易、
        # 上市天数、单日成交额等条件（base["valid"] 已含），否则「1亿/250只」
        # 这一格会与主回测对不上。
        adv_ok = (adv.reindex(dates) >= floor if floor > 0 else
                  pd.DataFrame(True, index=dates, columns=adv.columns))
        mask = adv_ok & base["valid"]
        sc = score.where(mask)
        for n in [150, 200, 250]:
            res = portfolio_backtest(sc, returns, dates, f"{floor_yi}亿/n={n}",
                                     cfg, top_n=n,
                                     buy_rank=int(round(0.8 * n)),
                                     sell_rank=int(round(1.3 * n)))
            row = _row(res["ret"], bench, res["turnover"], res["weights"],
                       base, f"门槛{floor_yi}亿·{n}只", cfg)
            row["流动性门槛(亿)"] = floor_yi
            row["持股数"] = n
            row["有效池(中位)"] = int(mask.sum(axis=1).median())
            row["口径"] = "主口径" if floor_yi >= min_adv_yi else "扩展池"
            rows.append(row)
    tbl = pd.DataFrame(rows).drop(columns=["构造"])
    cols = ["流动性门槛(亿)", "口径", "持股数", "有效池(中位)", "年化超额",
            "信息比率", "超额最大回撤", "跟踪误差", "月度胜率", "夏普比率",
            "月均换手", "容量(亿)"]
    tbl = tbl[cols]
    tbl.to_csv(OUTPUT_DIR / "construction_liquidity.csv", index=False,
               encoding="utf-8-sig")
    print("\n4. 流动性门槛 vs 容量（超额/IR/TE 均相对中证500）")
    print(tbl.round(4).to_string(index=False))
    return tbl


def construction_train_test(prep: dict, cfg=CFG) -> pd.DataFrame:
    """**选构造方式的证据表**：A / B / C（三个 λ）在训练期、测试期、全样本的并列。

    选法与选 λ 用同一把预先写定的尺子：**训练期（2020–2022）TE ∈ [3%, 8%]
    者中训练期 IR 最大**。规则只看训练期，测试期与全样本列是选完之后才看的，
    在此完整披露，供复核是否过拟合。`选中` 列标出 cfg.canonical_construction
    对应的那一行（C 的 λ 行由 λ 规则单独选出，同样只看训练期）。
    """
    from backtest import portfolio_backtest
    f, returns, dates = prep["factors"], prep["returns"], prep["dates"]
    score = rank_composite(f, cfg.alpha_items, cfg.alpha_signs, cfg.alpha_weights)
    bench = benchmark_returns(dates, cfg)["bench"]

    rets = {"A 等权 top-N": pd.Series(
        portfolio_backtest(score, returns, dates, "A", cfg, top_n=cfg.top_n,
                           buy_rank=cfg.buffer_buy,
                           sell_rank=cfg.buffer_sell)["ret"], index=dates)}
    rets["B 行业分层抽样"] = pd.Series(
        portfolio_from_weights(stratified_sample(score, cfg.top_n, prep, cfg),
                               prep, cfg)["ret"], index=dates)
    for lam in (3.0, 30.0, cfg.opt_lambda_te):
        w = optimized_weights(score, prep, lam, cfg)
        rets[f"C 跟踪优化 λ={lam:g}"] = pd.Series(
            portfolio_from_weights(w, prep, cfg)["ret"], index=dates)

    rows = []
    for k, r in rets.items():
        tr, te = r[r.index.year <= 2022], r[r.index.year > 2022]
        mt, ms, ma = (performance_metrics(tr, bench),
                      performance_metrics(te, bench),
                      performance_metrics(r, bench))
        rows.append({
            "构造": k,
            "训练_超额": mt["年化超额"], "训练_信息比率": mt["信息比率"],
            "训练_跟踪误差": mt["跟踪误差"],
            "测试_超额": ms["年化超额"], "测试_信息比率": ms["信息比率"],
            "测试_跟踪误差": ms["跟踪误差"],
            "全样本_超额": ma["年化超额"], "全样本_信息比率": ma["信息比率"],
            "全样本_跟踪误差": ma["跟踪误差"],
            "训练期TE达标(3%~8%)": 0.03 <= mt["跟踪误差"] <= 0.08,
        })
    tbl = pd.DataFrame(rows)
    tbl["选中"] = tbl["构造"].map(
        lambda s: ((cfg.canonical_construction == "stratified"
                    and s.startswith("B"))
                   or (cfg.canonical_construction == "optimized"
                       and s.startswith("C")
                       and f"λ={cfg.opt_lambda_te:g}" in s)))
    # 按预先规则（训练期 TE 达标者中训练期 IR 最大）重算一遍，作为代码自检，
    # 与 `选中` 列不一致就说明 config 没跟着规则改。
    ok = tbl[tbl["训练期TE达标(3%~8%)"]]
    rule_pick = ok.loc[ok["训练_信息比率"].idxmax(), "构造"]
    tbl.to_csv(OUTPUT_DIR / "construction_train_test.csv", index=False,
               encoding="utf-8-sig")
    print("\n3. 构造方式的训练/测试分解（选构造的规则只看训练期）")
    print(tbl.round(4).drop(columns=["选中"]).to_string(index=False))
    print(f"   预先规则（训练期 TE∈[3%,8%] 下 IR 最大）选中：{rule_pick}")
    return tbl


def run_constructions(prep: dict, bt: dict, cfg=CFG) -> dict:
    """构造层总入口。返回规范组合，作为下游唯一事实来源。"""
    canonical = bt.get("canonical") or canonical_portfolio(prep, cfg)
    holdings_sweep(prep, cfg)
    stratified_n_sweep(prep, cfg)
    stratified_mv_gamma(prep, cfg)
    buffer_effect(prep, cfg)
    ablation = construction_ablation(prep, cfg)
    train_test = construction_train_test(prep, cfg)
    opt_ablation = optimizer_factor_ablation(prep, cfg)
    turn_tbl = turnover_sensitivity(prep, cfg)
    exposure_check(prep, canonical["weights"], cfg)
    liquidity_sweep(prep, cfg)
    return {"ablation": ablation, "train_test": train_test,
            "opt_ablation": opt_ablation,
            "turnover": turn_tbl, "canonical": canonical}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from factors import prepare
    from backtest import run_backtest
    p = prepare()
    run_constructions(p, run_backtest(p))

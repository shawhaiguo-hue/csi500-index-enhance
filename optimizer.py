# -*- coding: utf-8 -*-
"""跟踪优化器：公募中证500 指数增强的**权重构造**引擎。

把「等权买分数前 N」换成「约束下最大化 alpha、同时惩罚相对基准的权重偏离」。
每期解一个凸二次规划：

    min   −aᵀw + λ‖w − w_b‖² + κ‖w − w_prev‖²
    s.t.   Σ_{i∈s} w_i = wb_s   （行业预算**锁定**基准，主动偏离 ≡ 0）
           0 ≤ w_i ≤ min(w_ub, 参与率·ADV_i / AUM_target)
           0.5·Σ|w_i − w_prev,i| ≤ τ

求解方式：行业预算锁定后，全池 QP 按行业**精确解耦**为 31 个小 QP，
每个有解析 KKT 解（ν 由预算约束定，二分即可），比整池 SLSQP 快两个数量级
且无收敛风险；`solve_period_slsqp` 保留为交叉验证用。换手约束靠 κ 二分
（见 `solve_period`），**不是**把权重往基准拉。

符号
----
a      中性化后的复合 alpha 分数（截面标准化，只在合格池内）
w_b    指数权重**代理** = 流通市值归一化。我们没有中证500 的真实成分权重，
       只能用它代理——它自身相对真实中证500 的 TE 约 3.9%，构成 TE 前沿的
       结构性下界，报告必须如实披露。
λ_te   偏离惩罚系数，越大越贴近指数、跟踪误差越低、超额越薄。
AUM    目标管理规模。优化器本身看不见流动性，会满仓压在高分但成交额刚过
       门槛的小票上，容量被单票锁死；逐股上限 w_i ≤ 10%·ADV_i/AUM 把
       「这笔交易会不会砸盘」直接写进约束。

与等权 top-N 的差别
------------------
等权组合相对市值加权指数天然是一个小盘 tilt，上一轮审计里 9.51% 超额中
约 7.5pp 来自这个 tilt。本模块把它显式变成「目标函数里的 λ·Σ(w−w_b)²」，
让因子选股成为超额的主来源，并用逐股流动性上限管住容量。
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from config import CFG, ROOT                        # ROOT = 含 data/ 的项目根

# 课程工具包（utils/）与代码同级，需要把项目根加进 sys.path
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.utils import calc_nav, _industry_on_date             # noqa: E402
from industry import industry_snapshot                          # noqa: E402


# --------------------------------------------------------------------------- #
# 基准权重与上下文
# --------------------------------------------------------------------------- #
def benchmark_weights(prep: dict, dates=None, cfg=CFG) -> pd.DataFrame:
    """指数权重代理：在合格池内按流通市值归一化（缺失/停牌处为 NaN）。

    注意：这是**代理**，不是中证500 官方权重。中证500 采用自由流通市值
    加权并带权重上限，与我们的代理同向但不完全一致，见报告披露章节。
    """
    dates = prep["dates"] if dates is None else pd.DatetimeIndex(dates)
    cols = prep["returns"].columns
    cm = prep["daily"]["circ_mv"].reindex(index=dates, columns=cols)
    valid = prep["valid"].reindex(index=dates, columns=cols)
    w = cm.where(valid).where(cm > 0)
    tot = w.sum(axis=1)
    return w.div(tot, axis=0)


def context(prep: dict, cfg=CFG) -> dict:
    """预计算各期共用的东西（基准权重、行业归属），供 λ 扫描复用。"""
    dates = prep["dates"]
    return {
        "dates": dates,
        "wb": benchmark_weights(prep, dates, cfg),
        "industries": industry_snapshot(cfg.industries),
    }


# --------------------------------------------------------------------------- #
# 单期求解
# --------------------------------------------------------------------------- #
def _industry_matrix(sectors: pd.Series) -> np.ndarray:
    """行业指示矩阵 A（n_sectors × n）。"""
    codes, inv = np.unique(sectors.to_numpy(), return_inverse=True)
    A = np.zeros((len(codes), len(sectors)))
    A[inv, np.arange(len(sectors))] = 1.0
    return A


def _repair(w: np.ndarray, ub: float) -> np.ndarray:
    """把解投影回 {w≥0, Σw=1, w≤ub}（迭代截断+归一，必然收敛到可行）。"""
    w = np.clip(np.asarray(w, float), 0.0, ub)
    for _ in range(100):
        s = w.sum()
        if s <= 0:
            return w
        w = w / s
        if w.max() <= ub + 1e-14:
            break
        w = np.clip(w, 0.0, ub)
    return w


def _blend_to_turnover(w: np.ndarray, wb: np.ndarray, wd: np.ndarray,
                       cap: float) -> np.ndarray:
    """**最后兜底**：换手超限时沿 wb→w 的线段做二分，找到恰好满足 cap 的权重。

    这条路会把 alpha 一起拉回基准，只有在 κ 任意大都不达标时才会走到
    （实测在自适应 κ 上界下从未触发；旧实现上界固定为 20λ，低 λ 时 73/73 期
    都被顶死并退化为这条兜底，把 λ≤3 的超额压到 0）。
    线段两端都满足预算/箱体/行业约束（凸组合保持可行性），换手关于步长单调。
    """
    def to(alpha):
        return 0.5 * np.abs(wb + alpha * (w - wb) - wd).sum()

    if to(0.0) >= cap:          # 连「全回基准」都超限，只能接受基准
        return wb.copy()
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if to(mid) <= cap:
            lo = mid
        else:
            hi = mid
    return wb + 0.5 * (lo + hi) * (w - wb)


def _sector_qp(a_s: np.ndarray, wb_s: np.ndarray, budget: float,
               lam: float, ub) -> np.ndarray:
    """单个行业内的箱体约束二次规划（解析 KKT 解）。

        max  Σ (a_i w_i − λ (w_i − wb_i)²)
        s.t. Σ w_i = budget,  0 ≤ w_i ≤ ub_i

    KKT：w_i = clip( wb_i + (a_i − ν) / (2λ), 0, ub_i )，
    ν 由预算约束唯一确定，Σw_i(ν) 关于 ν 单调递减 → 二分。
    λ→0 时退化为「按 alpha 从高到低填满预算」的贪婪解。

    `ub` 可为标量或**逐股向量**（流动性上限：w_i ≤ 参与率·ADV_i/AUM）。
    二分只要求 Σw_i(ν) 单调，逐股不同的 ub_i 不破坏这一点。
    """
    m = a_s.size
    if budget <= 0 or m == 0:
        return np.zeros(m)
    ub = np.broadcast_to(np.asarray(ub, float), a_s.shape).astype(float)
    # 上限由 solve_period 统一给出（已含「基准里有权重的股票至少能回到自身
    # 基准权重」的可行性放宽）。**这里不能再按 wb_s/anchor 抬上限**：κ 锚定的是
    # 漂移后的上期持仓，按 anchor 放宽会让跌破流动性门槛的持仓一直停在
    # 超过参与率上限的权重上（实测单票参与率一度到 27%）。
    ub_eff = ub
    ub_max = float(ub_eff.max())

    if lam <= 1e-12:                       # 纯 alpha 线性目标：贪婪填充
        w = np.zeros(m)
        remain = budget
        for j in np.argsort(-a_s):
            if remain <= 1e-15:
                break
            take = min(ub_eff[j], remain)
            w[j] = take
            remain -= take
        return w

    lo = float(a_s.min() - 2.0 * lam * ub_max - 1.0)
    hi = float(a_s.max() + 2.0 * lam * ub_max + 1.0)

    def total(nu):
        return float(np.clip(wb_s + (a_s - nu) / (2.0 * lam), 0.0, ub_eff).sum())

    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if total(mid) > budget:
            lo = mid
        else:
            hi = mid
    w = np.clip(wb_s + (a_s - 0.5 * (lo + hi)) / (2.0 * lam), 0.0, ub_eff)
    s = w.sum()
    if s > 0 and abs(s - budget) > 1e-12:
        w *= budget / s
    return w


def solve_period(a: np.ndarray, wb: np.ndarray, w_prev: np.ndarray,
                 sectors: pd.Series, lam: float = 300.0, eps: float = 0.02,
                 w_ub=0.02, turnover_cap: float = 0.50,
                 turnover_pen: float | None = None,
                 forced_sell: float = 0.0) -> dict:
    """解一期：行业内 QP 分解，返回权重与约束诊断。

    **行业预算锁定基准**（Σ_{i∈s} w_i = Σ_{i∈s} wb_i），因此组合的行业
    主动偏离恒为 0，严于公募 ±2% 的常规上限。在此约束下，全池 QP 按行业
    精确解耦为 31 个小 QP，各有解析解，比整池 SLSQP 快两个数量级且无收敛风险。
    换手用「wb→w 线段二分」兜底（两端都满足行业预算，凸组合保持可行）。

    `forced_sell`：上期持仓中**本期已不在合格池**（成交额跌破门槛等）的漂移
    权重，必须无条件卖出。它消耗换手预算但不参与优化——于是约束改为
    「池内换手 ≤ cap − ½·forced_sell」，回报的换手是两者之和，与
    `calc_nav` 的全股票口径一致。不扣这一项会把实测换手系统性低估 3~7pp
    （实测：忽略时 20% 的「上限」对应 23.6% 的真实换手、93% 的月份超限）。
    """
    # 基准里单票超过上限时，允许它至少回到自身基准权重（否则无可行解）
    ub_all = np.maximum(np.broadcast_to(np.asarray(w_ub, float), wb.shape),
                        wb * 1.000001)

    # 注意：wd 是**已漂移**的上期持仓，不重新归一——calc_nav 的换手口径
    # 用的也是漂移后的权重，归一化会让这里算出的换手与回测口径对不上。
    wd = np.asarray(w_prev, float)
    if wd.size != a.size or wd.sum() <= 0:
        wd = wb.copy()

    sec_codes = pd.unique(sectors)
    masks = [(sectors == s).to_numpy() for s in sec_codes]
    budgets = [float(wb[m].sum()) for m in masks]

    def _solve(kappa: float) -> np.ndarray:
        """在目标里加 κ‖w−wd‖²：锚点从基准滑向上期持仓，行业预算仍锁基准。"""
        if kappa <= 1e-12:
            anchor, lam_eff = wb, lam
        else:
            anchor = (lam * wb + kappa * wd) / (lam + kappa)
            lam_eff = lam + kappa
        out = np.zeros_like(wb)
        for m, b in zip(masks, budgets):
            if not m.any():
                continue
            seg = _sector_qp(a[m], anchor[m], b, lam_eff, ub_all[m])
            ssum = seg.sum()
            out[m] = seg * (b / ssum) if ssum > 1e-15 else seg
        return out

    w = _solve(0.0)
    forced_sell = float(max(forced_sell, 0.0))
    # 池内换手预算 = 总预算 − 被迫卖出消耗的那部分
    cap_eff = max(turnover_cap - 0.5 * forced_sell, 1e-4)
    to = float(0.5 * np.abs(w - wd).sum()) + 0.5 * forced_sell
    kappa_used, binding = 0.0, False
    if to > turnover_cap:
        binding = True
        # 换手关于 κ 单调递减 → 二分找到刚好达标的最小 κ。
        # 上界必须**自适应**：λ 小的时候目标解离上期持仓太远，需要的 κ 会
        # 超过 20λ；上界一刀切会把 κ 顶死、再退化为「拉回基准」的兜底，
        # 把 alpha 一起抹掉（实测 λ=1、上界 50 时 73/73 期都顶死）。
        if turnover_pen is not None:
            w = _solve(float(turnover_pen))
            kappa_used = float(turnover_pen)
            to = float(0.5 * np.abs(w - wd).sum()) + 0.5 * forced_sell
        else:
            hi = max(50.0, 20.0 * max(lam, 1.0))
            for _ in range(6):
                lo_in, hi_in = 0.0, hi
                for _ in range(20):
                    mid = 0.5 * (lo_in + hi_in)
                    if 0.5 * np.abs(_solve(mid) - wd).sum() > cap_eff:
                        lo_in = mid
                    else:
                        hi_in = mid
                if 0.5 * np.abs(_solve(hi_in) - wd).sum() <= cap_eff:
                    hi = hi_in
                    break
                hi *= 4.0            # 上界不够，放大四倍再来
            w = _solve(hi)
            kappa_used = float(hi)
            to = float(0.5 * np.abs(w - wd).sum()) + 0.5 * forced_sell
            if to > turnover_cap:    # 兜底：任何 κ 都不达标时退回基准
                w = _blend_to_turnover(w, wb, wd, cap_eff)
                to = float(0.5 * np.abs(w - wd).sum()) + 0.5 * forced_sell

    tot = w.sum()
    if tot > 0 and abs(tot - 1.0) > 1e-10:
        w *= 1.0 / tot

    A = _industry_matrix(sectors)
    sec_dev = np.abs(A @ w - A @ wb)
    return {
        "w": w,
        "sector_max_dev": float(sec_dev.max()),
        "sector_sum_dev": float(sec_dev.sum()) / 2.0,
        "turnover": to,
        "forced_sell": forced_sell,
        "covered": float(w.sum()),
        "kappa": kappa_used,
        "turnover_binding": binding,
        "ub": ub_all if np.ndim(ub_all) == 0 else float(np.min(ub_all)),
    }


def solve_period_slsqp(a: np.ndarray, wb: np.ndarray, sectors: pd.Series,
                       lam: float, w_ub: float, x0: np.ndarray | None = None):
    """整池 SLSQP（行业等式约束），仅用于**交叉验证**解析分解是否正确。"""
    n = a.size
    A = _industry_matrix(sectors)
    wb_sec = A @ wb
    ub = float(max(w_ub, wb.max() * 1.000001))

    def obj(w):
        d = w - wb
        return float(-a @ w + lam * (d @ d))

    def jac(w):
        return -a + 2.0 * lam * (w - wb)

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0,
             "jac": lambda w: np.ones_like(w)}]
    for k in range(A.shape[0]):
        ak = A[k]
        f = (lambda kk: (lambda w: float(ak @ w) - float(wb_sec[kk])))(k)

        def jf(w, kk=k):
            return A[kk]
        cons.append({"type": "eq", "fun": f, "jac": jf})

    res = minimize(obj, x0 if x0 is not None else wb.copy(), jac=jac,
                   method="SLSQP", bounds=[(0.0, ub)] * n, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-10})
    return _repair(res.x, ub), bool(res.success)


# --------------------------------------------------------------------------- #
# 全期权重
# --------------------------------------------------------------------------- #
def optimized_weights(alpha_score: pd.DataFrame, prep: dict, lam: float,
                      cfg=CFG, ctx: dict | None = None, verbose: bool = False,
                      diagnostics: bool = False):
    """逐期求解，返回 T×S 权重表（不在合格池内权重为 0）。

    优化域 = 合格池（valid 且 circ_mv>0），而不是「有分数」的子集——这样
    基准权重的归一化口径与行业约束完全一致，也不会因为财务因子早年覆盖
    不足而把半个池子排除在外。分数缺失的股票 alpha 记 0（中性），只在
    满足行业/权重约束时被动持有。
    """
    dates = prep["dates"]
    score = alpha_score.reindex(index=dates)
    cols = score.columns
    ctx = ctx or context(prep, cfg)
    wb_all, ind = ctx["wb"], ctx["industries"]
    returns = prep["returns"].reindex(index=dates, columns=cols)
    # 逐股流动性上限所需：目标规模下的日均成交额
    adv = (prep["daily"]["amount"]
           .rolling(cfg.opt_adv_window, min_periods=5).mean()
           .reindex(index=dates, columns=cols) * 1000.0)

    out = np.zeros((len(dates), len(cols)))
    prev = np.zeros(len(cols))              # 上期末持仓（全股票口径）
    has_prev = False
    diag = []

    for i, d in enumerate(dates):
        s = score.loc[d].to_numpy(float)
        wb_d = wb_all.loc[d, cols].to_numpy(float)
        ok = np.isfinite(wb_d) & (wb_d > 0)
        # **卖出侧容差**：已持有、本期仍能交易（有收益数据、20 日均成交额可算）
        # 但跌破流动性门槛的股票，允许继续持有、只受权重上限约束，不必清仓。
        # 否则「买入门槛」会被当成「卖出触发」——实测有 16% 的换手预算
        # 花在被迫抛售刚跌破 1 亿门槛的持仓上（2020-04 单月 24% 权重）。
        r_all = returns.loc[d].to_numpy(float)
        carry = ((prev > 0) & ~ok
                 & np.isfinite(r_all)
                 & np.isfinite(adv.loc[d].to_numpy(float)))
        ok_eff = ok | carry
        if ok.sum() < cfg.opt_min_names:
            diag.append({"date": d, "n": int(ok.sum()), "ok": False})
            continue
        idx = np.flatnonzero(ok_eff)

        # alpha：在有分数的子集内标准化，缺失记 0（= 截面前 50% 的中性水平）
        known = np.isfinite(s[idx])
        a = np.zeros(len(idx))
        if known.sum() >= cfg.opt_min_names:
            sc = s[idx][known]
            sd = sc.std(ddof=0)
            a[known] = (sc - sc.mean()) / (sd if sd > 1e-12 else 1.0)

        wb = np.where(np.isfinite(wb_d), wb_d, 0.0)[idx]
        wb = wb / wb.sum()          # carry 名 wb=0，不进入基准权重归一

        sec = _industry_on_date(ind, d)[cfg.industries].reindex(cols[idx]).fillna("UNK")

        if has_prev:
            r = np.where(np.isfinite(r_all), r_all, 0.0)
            drift = (1.0 + r) * prev              # 全股票口径的漂移后持仓
            wp = drift[idx]
            # 仍无法保留的上期持仓（停牌 / 无成交额数据）必须卖出，
            # 这部分换手是强制性的，要占掉换手预算。
            forced = float(drift[~ok_eff].sum())
        else:
            wp = wb.copy()
            forced = 0.0
        if not np.isfinite(wp).all() or wp.sum() <= 0:
            wp = wb.copy()
            forced = 0.0

        # 单票上限 = min(集中度上限, 目标规模下的流动性上限)
        if cfg.opt_aum_target > 0:
            adv_i = np.nan_to_num(adv.loc[d].to_numpy(float)[idx], nan=0.0)
            ub = np.minimum(cfg.opt_w_ub,
                            cfg.max_participation * adv_i / cfg.opt_aum_target)
        else:
            ub = cfg.opt_w_ub

        res = solve_period(a, wb, wp, sec, lam=lam, eps=cfg.opt_eps_ind,
                           w_ub=ub,
                           turnover_cap=cfg.opt_turnover_cap,
                           forced_sell=forced)
        w = res["w"]
        # 诊断：有多少只被流动性/集中度上限顶住；有多少只被数值兜底放宽
        n_cap = int((w >= np.asarray(ub) - 1e-9).sum()) if np.ndim(ub) else 0

        row = np.zeros(len(cols))
        row[idx] = w
        out[i] = row
        prev = row
        has_prev = True

        diag.append({"date": d, "n": int(len(idx)),
                     "sector_max_dev": res["sector_max_dev"],
                     "sector_sum_dev": res["sector_sum_dev"],
                     "turnover": res["turnover"],
                     "forced_sell": res["forced_sell"],
                     "kappa": res["kappa"],
                     "turnover_binding": res["turnover_binding"],
                     "ub": res["ub"], "n_cap": n_cap,
                     "eff_n": 1.0 / max(float((w ** 2).sum()), 1e-12)})

        if verbose and (i % 12 == 0 or i == len(dates) - 1):
            print(f"  [{d.date()}] n={len(idx):3d} 有效持股={diag[-1]['eff_n']:6.1f} "
                  f"行业偏离={res['sector_max_dev']:.2%} "
                  f"换手={res['turnover']:.1%}")

    weights = pd.DataFrame(out, index=dates, columns=cols)
    if diagnostics:
        return weights, pd.DataFrame(diag).set_index("date")
    return weights


# --------------------------------------------------------------------------- #
# 组合绩效
# --------------------------------------------------------------------------- #
def portfolio_from_weights(weights: pd.DataFrame, prep: dict, cfg=CFG) -> dict:
    """把权重表变成 nav/ret/turnover（复用 utils.calc_nav，口径与主回测一致）。"""
    returns = prep["returns"].fillna(0.0)
    w = weights.reindex(index=prep["dates"], columns=returns.columns).fillna(0.0)
    res = calc_nav(returns, w, comsn=cfg.comsn)
    return {"weights": w, "ret": res["pnl"], "nav": res["nav"],
            "turnover": res["turnover"]}


def effective_n(weights: pd.DataFrame) -> pd.Series:
    """有效持股数 = 1 / Σw²（每期）。"""
    w = weights.fillna(0.0).to_numpy(float)
    s2 = (w ** 2).sum(axis=1)
    return pd.Series(np.where(s2 > 0, 1.0 / np.maximum(s2, 1e-12), np.nan),
                     index=weights.index)


def industry_active_deviation(weights: pd.DataFrame, prep: dict, cfg=CFG,
                              ctx: dict | None = None) -> pd.DataFrame:
    """每期行业主动偏离：max|偏离| 与单边偏离 Σ|偏离|/2。

    与优化器同一口径：全合格池基准、缺失行业归入 "UNK"。
    """
    ctx = ctx or context(prep, cfg)
    wb, ind = ctx["wb"], ctx["industries"]
    dev_max, dev_sum = [], []
    for d in weights.index:
        w = weights.loc[d]
        b = wb.loc[d, weights.columns]
        ind_d = ind_all = _industry_on_date(ind, d)[cfg.industries]
        sw = w.groupby(ind_d.reindex(w.index).fillna("UNK")).sum()
        sb = b.groupby(ind_all.reindex(b.index).fillna("UNK")).sum()
        sb = sb.reindex(sw.index).fillna(0.0)
        dev = (sw - sb).abs()
        dev_max.append(float(dev.max()))
        dev_sum.append(float(dev.sum()) / 2.0)
    return pd.DataFrame({"行业最大偏离": dev_max, "行业单边偏离": dev_sum},
                        index=weights.index)


# --------------------------------------------------------------------------- #
# λ 扫描：TE–超额 前沿
# --------------------------------------------------------------------------- #
DEFAULT_LAMBDAS = (0.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)


def lambda_sweep(alpha_score: pd.DataFrame, prep: dict, cfg=CFG,
                 lams=DEFAULT_LAMBDAS, out_dir=None,
                 train_end: int = 2022) -> pd.DataFrame:
    """扫 λ_te，输出全样本 + 训练/测试期的跟踪误差–超额前沿。

    选择规则（**先定后测**）：在训练期(≤train_end) TE 落 [3%,5%] 的 λ 中
    取 IR 最大者。测试期只用于如实汇报，不参与选择。
    """
    from backtest import benchmark_returns, performance_metrics

    bench = benchmark_returns(prep["dates"], cfg)["bench"]
    ctx = context(prep, cfg)
    rows = []
    for lam in lams:
        w, diag = optimized_weights(alpha_score, prep, lam, cfg, ctx=ctx,
                                    diagnostics=True)
        res = portfolio_from_weights(w, prep, cfg)
        m = performance_metrics(res["ret"], bench)
        eff = effective_n(res["weights"])
        row = {
            "lambda": float(lam),
            "年化超额": m["年化超额"], "跟踪误差": m["跟踪误差"],
            "信息比率": m["信息比率"], "超额最大回撤": m["超额最大回撤"],
            "年化收益": m["年化收益"], "月度胜率": m["月度胜率"],
            "平均单边换手": float(res["turnover"].mean()),
            "有效持股数": float(eff.mean()),
            # 换手约束触发情况：λ 小的时候目标解离上期持仓太远，κ 会被顶到
            # 上界、组合冻结在上期持仓上，alpha 反而表达不出来。
            "换手约束触发期占比": float(diag["turnover_binding"].mean()),
            "平均kappa": float(diag["kappa"].mean()),
        }
        r = res["ret"]
        for label, mask in [("train", r.index.year <= train_end),
                            ("test", r.index.year > train_end)]:
            mm = performance_metrics(r[mask], bench)
            row[f"{label}_超额"] = mm["年化超额"]
            row[f"{label}_TE"] = mm["跟踪误差"]
            row[f"{label}_IR"] = mm["信息比率"]
        rows.append(row)
        print(f"  λ={lam:>8.1f}  全样本 超额={m['年化超额']:+.2%} "
              f"TE={m['跟踪误差']:.2%} IR={m['信息比率']:.2f}  |  "
              f"test 超额={row['test_超额']:+.2%} TE={row['test_TE']:.2%} "
              f"IR={row['test_IR']:.2f}  有效持股={eff.mean():5.1f}  "
              f"换手顶格={row['换手约束触发期占比']:.0%}")

    tbl = pd.DataFrame(rows)
    if out_dir is not None:
        tbl.to_csv(Path(out_dir) / "optimizer_lambda_sweep.csv",
                   index=False, encoding="utf-8-sig")
    return tbl


def pick_lambda(tbl: pd.DataFrame, te_lo: float = 0.03, te_hi: float = 0.08,
                period: str = "train", min_lambda: float = 0.0) -> float:
    """按预设规则选 λ：`period` 期 TE 落 [te_lo,te_hi] 且 λ≥min_lambda 者中 IR 最大。

    区间取公募指增的**定义性**跟踪误差带 3%–8%（不是事后挑的窄区间）。
    `min_lambda` 是**模型形式约束**而非绩效约束：λ=0 时目标里没有「相对指数
    权重偏离」的惩罚项，构造就退化回「行业预算 + 箱体约束下的 alpha 最大化」，
    不再是跟踪优化器。规则取 λ>0，等于要求这个惩罚项必须存在。
    注意本实现的 TE 前沿有 3.9% 的**结构性下界**——流通市值代理基准自身
    相对真实中证500 就有 3.9% 的 TE，任何 λ 都无法低于它，因此区间下沿
    实际不可达，选 λ 由「训练期 IR 最大」主导。没有满足者时退回最接近中点的 λ。
    """
    te_col, ir_col = f"{period}_TE", f"{period}_IR"
    if te_col not in tbl:
        te_col, ir_col = "跟踪误差", "信息比率"
    inside = tbl[(tbl[te_col] >= te_lo) & (tbl[te_col] <= te_hi)
                 & (tbl["lambda"] >= min_lambda)]
    if len(inside):
        return float(inside.sort_values(ir_col, ascending=False).iloc[0]["lambda"])
    mid = (te_lo + te_hi) / 2
    return float(tbl.iloc[(tbl[te_col] - mid).abs().argmin()]["lambda"])


# --------------------------------------------------------------------------- #
# 规范组合 & 代理基准质量
# --------------------------------------------------------------------------- #
def canonical_portfolio(prep: dict, cfg=CFG) -> dict:
    """**单一事实来源**：本项目最终产品组合（多因子分数 → 构造层）。

    构造方式由 `cfg.canonical_construction` 决定：
      - "stratified"（默认，产品）= 行业分层等比例抽样；
      - "optimized"（研究模型）= 跟踪优化器 QP，λ = cfg.opt_lambda_te。
    两者的选择规则见 config.py 中该字段的注释（训练期 TE∈[3%,8%] 下 IR 最大）。

    下游 product.py / attribution.py / factor_analysis.py 全部消费这个 dict，
    不再各自用「等权 top-N」重算一遍，避免口径分叉。
    """
    from backtest import rank_composite, benchmark_returns, performance_metrics

    score = rank_composite(prep["factors"], cfg.alpha_items,
                           cfg.alpha_signs, cfg.alpha_weights)
    kind = getattr(cfg, "canonical_construction", "optimized")
    if kind == "stratified":
        # 延迟导入：construction.py 在模块层导入了本模块，直接 import 会成环。
        from construction import stratified_sample
        w = stratified_sample(score, cfg.top_n, prep, cfg)
        diag, lam = None, float("nan")
        name = f"行业分层抽样（{'+'.join(cfg.alpha_items)}）"
    elif kind == "optimized":
        w, diag = optimized_weights(score, prep, cfg.opt_lambda_te, cfg,
                                    diagnostics=True)
        lam = cfg.opt_lambda_te
        name = f"优化跟踪（{'+'.join(cfg.alpha_items)}）"
    else:
        raise ValueError(f"未知的 canonical_construction: {kind!r}")

    res = portfolio_from_weights(w, prep, cfg)
    bench = benchmark_returns(prep["dates"], cfg)["bench"]
    m = performance_metrics(res["ret"], bench)
    return {
        "name": name,
        "construction": kind,
        "score": score, "weights": w,
        "ret": res["ret"], "nav": res["nav"], "turnover": res["turnover"],
        "metrics": m, "effective_n": effective_n(w),
        "industry_dev": industry_active_deviation(w, prep, cfg),
        "lambda": lam, "diagnostics": diag,
    }


def proxy_tracking(prep: dict, cfg=CFG) -> dict:
    """代理基准自身相对真实中证500 的表现——**跟踪误差的结构性地板**。

    我们没有中证500 的官方权重，只能用流通市值归一代理。代理组合相对真实
    指数的 TE 就是任何优化组合无法消除的那部分风险；报告必须披露它，否则
    「TE 3%~8%」会被误读为全部可控。
    """
    from backtest import benchmark_returns, performance_metrics

    wb = benchmark_weights(prep).fillna(0.0)
    wb = wb.reindex(index=prep["dates"], columns=prep["returns"].columns)
    wb = wb.div(wb.sum(axis=1), axis=0).fillna(0.0)
    r = calc_nav(prep["returns"].fillna(0.0), wb, comsn=0.0)["pnl"]
    r = pd.Series(r, index=prep["dates"])
    bench = benchmark_returns(prep["dates"], cfg)["bench"]
    m = performance_metrics(r, bench)
    return {"ret": r, "metrics": m}

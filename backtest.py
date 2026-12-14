# -*- coding: utf-8 -*-
"""中证500 指数增强回测：主模型（跟踪优化）× 构造消融 × 两条基准。

- **主模型** = 多因子（行业+市值中性化）→ 跟踪优化器（`optimizer.py`）
- 消融对照 = 同一份多因子分数下的「等权 top-250」；再往下一档是
  「中性化单因子 BP」，最朴素的是「BP 未中性化」。三级递进用来把
  「中性化的贡献」和「多因子 + 构造的贡献」分开归因。

考核重心不是夏普，而是 **年化超额(Alpha)、信息比率、超额最大回撤、跟踪误差**
（外加公募常用的上行/下行捕获率）——这是公募指数增强的评价口径，也是能不能
叫「指数增强」的判据。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from config import CFG, ROOT, OUTPUT_DIR                    # noqa: E402
sys.path.insert(0, str(ROOT))

from utils.utils import calc_nav                           # noqa: E402
from utils.stockselection import fac_selection, stock_selection  # noqa: E402
from utils.FactorTest import factor_test                  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 三个模型统一的键名 / 图例 / 配色（顺序即消融递进顺序）
# 因子数由 config 决定，标签不写死，避免换了因子集后图例与表格对不上。
_N_FACTORS = len(CFG.alpha_items)
_FACTOR_LABEL = ("单因子" if _N_FACTORS == 1 else "双因子"
                 if _N_FACTORS == 2 else "三因子" if _N_FACTORS == 3
                 else f"{_N_FACTORS}因子")
MODELS = [
    ("research", f"等权 top-250（{_FACTOR_LABEL}，消融）", "#c0392b"),
    ("neutral", "中性化单因子（BP）", "#27ae60"),
    ("baseline", "基准模型（BP·未中性化）", "#2980b9"),
]

# 规范组合是主模型；上面的等权版本留作**构造消融**对照。
# 主模型的构造方式由 cfg.canonical_construction 决定（见 config.py）：
# 选构造与选 λ 用同一把预先写定的尺子（训练期 TE∈[3%,8%] 下 IR 最大）。
_CANON_NAME = ("行业分层抽样"
               if getattr(CFG, "canonical_construction", "optimized")
               == "stratified" else "跟踪优化")
CANONICAL_MODEL = ("canonical", f"主模型（{_FACTOR_LABEL}·{_CANON_NAME}）",
                   "#8e44ad")


# --------------------------------------------------------------------------- #
# 复合因子
# --------------------------------------------------------------------------- #
def rank_composite(factors: dict, items: list[str], signs: list[int],
                   weights: list[float] | None = None) -> pd.DataFrame:
    """逐期横截面百分位排名后按方向加权求和（rank 合成，抗极端值）。

    方向约定：sign=+1 表示因子值越大越好；-1 表示越小越好。
    weights：各因子的相对权重（默认等权），与 items 等长。
    """
    if weights is None:
        weights = [1.0] * len(items)
    parts = [w * s * factors[k].rank(axis=1, pct=True)
             for k, s, w in zip(items, signs, weights)]
    return sum(parts)


def composite_scores(prep: dict, cfg=CFG) -> dict[str, pd.DataFrame]:
    """三级递进的模型打分（消融设计，用来把「中性化」和「多因子」分开归因）。

    - 基准模型  baseline : BP 单因子，**不做任何中性化**（教科书朴素做法）
    - 中性单因子 neutral : BP 单因子 + 行业中性化 + 市值中性化
    - 研究模型  research : cfg.alpha_items 多因子 + 行业/市值中性化

    baseline → neutral 的差值 = 中性化的贡献；
    neutral  → research 的差值 = 多因子的贡献。
    这比「模型 A 对模型 B」的单点对比更能回答「到底哪一步起了作用」。

    三者都在**中证500 成分池**内打分：池外股票在 `prepare` 里已被 `valid`
    置为 NaN，`fac_selection` 只会从有值的股票里取 top_n。
    """
    raw, f = prep["raw_monthly"], prep["factors"]
    return {
        "baseline": rank_composite(raw, ["BP"], [1]),
        "neutral": rank_composite(f, ["BP"], [1]),
        "research": rank_composite(f, cfg.alpha_items, cfg.alpha_signs,
                                   cfg.alpha_weights),
    }


# --------------------------------------------------------------------------- #
# 基准指数
# --------------------------------------------------------------------------- #
def _load_index_close(filename: str, dates: pd.DatetimeIndex) -> pd.Series:
    """读取指数日线（BaoStock 单股格式），对齐到月末日期。"""
    df = pd.read_csv(ROOT / "data" / filename, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"])
    s = df.set_index("date")["close"].sort_index()
    s = s.reindex(s.index.union(dates)).ffill().reindex(dates)
    return s


def benchmark_returns(dates: pd.DatetimeIndex, cfg=CFG) -> dict[str, pd.Series]:
    """基准的月末收益。

    主基准：
      - `bench` / `bench_price`：中证500 **价格**指数（000905，benchmark.csv）
      - `tri` / `tri_price`：中证500 **全收益**指数（H00905），若已下载
    对照基准：沪深300（csi300_daily.csv）。

    **两种口径必须同时披露**：成分股的现金分红在价格指数里被剔除、在组合
    收益里（后复权价）被保留，所以「对价格指数的超额」里含分红，「对全收益
    指数的超额」才是真正跑赢可投资基准的部分。见 `benchmark_convention()`。
    """
    b = _load_index_close(cfg.benchmark_file, dates)
    alt = _load_index_close(cfg.alt_benchmark_file, dates)
    out = {
        "bench": b.pct_change(fill_method=None),
        "bench_price": b,
        "alt": alt.pct_change(fill_method=None),
        "alt_price": alt,
        "tri": None,
        "tri_price": None,
    }
    tri_file = ROOT / "data" / cfg.tri_benchmark_file
    if tri_file.exists():
        tri = _load_index_close(cfg.tri_benchmark_file, dates)
        out.update(tri=tri.pct_change(fill_method=None), tri_price=tri)
    return out


def net_of_fees(gross_ret: pd.Series, cfg=CFG) -> pd.Series:
    """扣管理费 + 托管费的月度收益（公募口径，无业绩提成）。

    费率按年化折算到月（/12）。组合与产品的净收益口径都走这里，
    避免两处各写一遍公式后悄悄漂移。
    """
    return gross_ret - (cfg.mgmt_fee + cfg.custody_fee) / 12.0


# --------------------------------------------------------------------------- #
# 绩效指标
# --------------------------------------------------------------------------- #
def performance_metrics(ret: pd.Series, bench_ret: pd.Series,
                        periods_per_year: float = 12.0) -> dict:
    """公募指增口径的绩效指标。

    按考核重要性排序：年化超额 → 信息比率 → 超额最大回撤 → 跟踪误差，
    之后才是常规的收益/波动/夏普/最大回撤。

    - 年化超额 = 月度超额收益的算术平均 × 12
    - 跟踪误差 = 月度超额收益的标准差 × √12
    - 信息比率 = 年化超额 / 跟踪误差
    - 超额最大回撤 = 超额收益累计净值（1+ex 连乘）的最大回撤
    - 月度胜率 = 超额收益为正的月份占比
    """
    ret = ret.dropna()
    n = len(ret)
    nav = (1 + ret).cumprod()
    ann_ret = nav.iloc[-1] ** (periods_per_year / n) - 1
    ann_vol = ret.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe = ann_ret / ann_vol if ann_vol else np.nan
    mdd = (nav / nav.cummax() - 1).min()

    b = bench_ret.reindex(ret.index).dropna()
    ex = (ret - b).dropna()
    ann_excess = ex.mean() * periods_per_year
    te = ex.std(ddof=1) * np.sqrt(periods_per_year)
    ir = ann_excess / te if te else np.nan
    ex_nav = (1 + ex).cumprod()
    ex_mdd = (ex_nav / ex_nav.cummax() - 1).min()
    win = (ex > 0).mean()

    # 上行/下行捕获率（公募 FOF 与指增常用的非对称性指标）：
    # 基准上涨月份的月均收益里组合拿到多少；下跌月份里组合跌多少。
    b_up, b_dn = b > 0, b < 0
    up_cap = (ret.reindex(b.index)[b_up].mean() / b[b_up].mean()
              if b_up.any() and abs(b[b_up].mean()) > 1e-12 else np.nan)
    dn_cap = (ret.reindex(b.index)[b_dn].mean() / b[b_dn].mean()
              if b_dn.any() and abs(b[b_dn].mean()) > 1e-12 else np.nan)

    return {
        "上行捕获率": up_cap,
        "下行捕获率": dn_cap,
        "年化超额": ann_excess,
        "信息比率": ir,
        "超额最大回撤": ex_mdd,
        "跟踪误差": te,
        "月度胜率": win,
        "年化收益": ann_ret,
        "年化波动": ann_vol,
        "夏普比率": sharpe,
        "最大回撤": mdd,
    }


def benchmark_convention(ret: pd.Series, bench: dict, cfg=CFG) -> pd.DataFrame:
    """「毛/净 × 价格指数/全收益指数」四格表：超额到底有多少是分红。

    组合收益用后复权价（含分红），价格指数不含分红。两者之差在样本内年化
    约 1.5pp，**全部落在超额里**——所以同一只组合对价格指数的超额看起来
    更高，对全收益指数才是「跑赢可投资基准」的真实 alpha。公募指增的合同
    基准通常写「中证500 收益率」，实践中以价格指数考核，但募资材料/委托
    人尽调常按全收益口径复核，两种数都要能对上。

    t 值 = 月度超额均值 / 标准差 × √n（≈ IR × √(n/12)），给出「超额是否
    只是运气」的粗判。n = 72 时 |t| > 2 才勉强显著。
    """
    gross = ret.dropna()
    rows = []
    cases = [("毛收益（仅扣交易成本）", gross),
             ("净收益（扣管理费+托管费）", net_of_fees(gross, cfg))]
    foes = [("中证500 价格指数", bench.get("bench")),
            ("中证500 全收益指数", bench.get("tri"))]
    for r_label, r in cases:
        for b_label, b in foes:
            if b is None:
                continue
            m = performance_metrics(r, b)
            ex = (r - b.reindex(r.index)).dropna()
            n = len(ex)
            sd = ex.std(ddof=1)
            t = float(ex.mean() / sd * np.sqrt(n)) if n > 2 and sd else np.nan
            rows.append({
                "收益口径": r_label, "基准口径": b_label,
                "样本月数": n,
                "组合年化": m["年化收益"],
                "基准年化": float((1 + b.reindex(r.index).dropna())
                                .prod() ** (12 / n) - 1) if n else np.nan,
                "年化超额": m["年化超额"],
                "跟踪误差": m["跟踪误差"],
                "信息比率": m["信息比率"],
                "超额最大回撤": m["超额最大回撤"],
                "月度胜率": m["月度胜率"],
                "t值": t,
            })
    return pd.DataFrame(rows)


def buffer_selection(score: pd.DataFrame, n: int,
                     buy_rank: int, sell_rank: int) -> np.ndarray:
    """带缓冲带的选股，返回与 fac_selection 同格式的 (T, n) 列下标数组。

    每期 eligible = {上一期持仓中 rank < sell_rank} ∪ {rank < buy_rank}，
    在 eligible 内按分数取前 n；不足则从剩余未持仓按分数补齐到 n。

    缓冲带作用：持仓在 buy_rank~sell_rank 之间波动时不换手，只有跌出
    sell_rank 才卖出、进入 buy_rank 才买入，从而压降月均换手。
    """
    arr = score.values
    T, D = arr.shape
    out = np.full((T, n), np.nan)
    prev_hold = set()
    for t in range(T):
        row = arr[t]
        non_nan = np.where(~np.isnan(row))[0]
        if len(non_nan) == 0:
            prev_hold = set()
            continue
        order = non_nan[np.argsort(row[non_nan])[::-1]]      # 分数降序
        rank_of = {c: r for r, c in enumerate(order)}          # 0-based 排名
        eligible = {c for c in prev_hold if rank_of.get(c, 1 << 30) < sell_rank}
        eligible.update(order[:buy_rank])
        chosen = [c for c in order if c in eligible][:n]
        if len(chosen) < n:
            for c in order:
                if len(chosen) >= n:
                    break
                if c not in chosen:
                    chosen.append(c)
        out[t, :len(chosen)] = chosen
        prev_hold = set(chosen)
    return out


def portfolio_backtest(score: pd.DataFrame, returns: pd.DataFrame,
                       dates: pd.DatetimeIndex, name: str,
                       cfg=CFG, top_n: int | None = None,
                       use_buffer: bool | None = None,
                       buy_rank: int | None = None,
                       sell_rank: int | None = None) -> dict:
    """按复合因子取前 N 等权逐月调仓，返回净值与指标。

    buy_rank/sell_rank 不填时用 cfg 的绝对值；构造层扫持股数时会传
    「相对 n 的倍数」，避免改全局配置。
    """
    n = top_n if top_n is not None else cfg.top_n
    buf = cfg.use_buffer if use_buffer is None else use_buffer
    if buf:
        br = cfg.buffer_buy if buy_rank is None else buy_rank
        sr = cfg.buffer_sell if sell_rank is None else sell_rank
        holdings = buffer_selection(score, n, br, sr)
    else:
        holdings = fac_selection(score, n, keep="num")
    weights = stock_selection(returns.columns, holdings, dates)
    out = calc_nav(returns.fillna(0), weights, comsn=cfg.comsn)
    ret = out["pnl"]  # 已扣成本的月度组合收益
    return {"name": name, "nav": out["nav"], "ret": ret,
            "turnover": out["turnover"], "weights": weights}


# --------------------------------------------------------------------------- #
# 绘图与落盘
# --------------------------------------------------------------------------- #
def plot_comparison(results: dict, bench_price: pd.Series,
                    bench_label: str = "中证500", models=None) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for key, label, color in (models or MODELS):
        nav = results[key]["nav"]
        ax.plot(nav.index, nav / nav.iloc[0], label=label, lw=1.8, color=color)
    bp = bench_price / bench_price.iloc[0]
    ax.plot(bp.index, bp, label=bench_label, lw=1.5, color="#7f8c8d", ls="--")
    ax.axhline(1.0, color="black", lw=0.8, ls=":")
    ax.set_title("中证500 指数增强：策略净值对比（月末调仓，扣交易成本）")
    ax.set_ylabel("累计净值")
    ax.grid(ls=":")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "backtest_nav_compare.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def plot_excess(results: dict, bench_ret: pd.Series, models=None) -> None:
    """超额收益累计曲线——公募指增最常被投资者看的一张图。"""
    fig, ax = plt.subplots(figsize=(9, 4))
    for key, label, color in (models or MODELS):
        ex = (results[key]["ret"] - bench_ret.reindex(
            results[key]["ret"].index)).dropna()
        ax.plot(ex.index, (1 + ex).cumprod(), label=label, lw=1.8, color=color)
    ax.axhline(1.0, color="black", lw=0.8, ls=":")
    ax.set_title("相对中证500 的超额收益累计曲线")
    ax.set_ylabel("超额净值")
    ax.grid(ls=":")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "backtest_excess_nav.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def run_backtest(prep: dict, cfg=CFG, canon: dict | None = None) -> dict:
    """完整回测：等权三档消融 + 规范优化组合（主模型）+ 两条基准。

    `canon` 由 `optimizer.canonical_portfolio` 产出。传入时它是**主模型**，
    等权多因子版降级为构造消融的一档——避免「主表用等权、下游用优化」
    两套口径并存。
    """
    returns, dates = prep["returns"], prep["dates"]
    scores = composite_scores(prep, cfg)
    bench = benchmark_returns(dates, cfg)
    b_main, b_alt = bench["bench"], bench["alt"]

    # 复合因子的 IC/分组诊断（顺带保存 FT_*.png）
    for key, score in scores.items():
        factor_test(score, returns, NumOfGroup=5, DispFlag=False,
                    PlotFlag=True, comsn=0, name=f"composite_{key}",
                    save_path=str(OUTPUT_DIR))

    label_of = {k: lab for k, lab, _ in MODELS}
    results = {}
    rows = []
    for key, score in scores.items():
        res = portfolio_backtest(score, returns, dates, key, cfg)
        results[key] = res
        m = performance_metrics(res["ret"], b_main)
        m["模型"] = label_of[key]
        m["月均换手率"] = res["turnover"].mean()
        rows.append(m)

    if canon is not None:
        results["canonical"] = {"ret": canon["ret"], "nav": canon["nav"],
                                "turnover": canon["turnover"]}
        m = performance_metrics(canon["ret"], b_main)
        m["模型"] = CANONICAL_MODEL[1]
        m["月均换手率"] = float(canon["turnover"].iloc[1:].mean())
        rows.append(m)

    # 两条基准自身作为对照行
    for label, s in [("中证500", b_main), ("沪深300", b_alt)]:
        m = performance_metrics(s.dropna(), s)
        m.update({"模型": label, "月均换手率": np.nan})
        rows.append(m)

    cols = ["年化超额", "信息比率", "超额最大回撤", "跟踪误差",
            "上行捕获率", "下行捕获率", "月度胜率",
            "年化收益", "年化波动", "夏普比率", "最大回撤", "月均换手率"]
    perf = pd.DataFrame(rows).set_index("模型").reindex(columns=cols)
    perf.to_csv(OUTPUT_DIR / "backtest_performance.csv", encoding="utf-8-sig")

    # 主模型的「毛/净 × 价格/全收益」四格表（基准口径披露）
    conv = pd.DataFrame()
    if canon is not None and bench.get("tri") is not None:
        conv = benchmark_convention(canon["ret"], bench, cfg)
        conv.to_csv(OUTPUT_DIR / "benchmark_convention.csv", index=False,
                    encoding="utf-8-sig")

    nav_df = pd.DataFrame({k: results[k]["nav"] for k in results})
    nav_df["中证500"] = (bench["bench_price"]
                        / bench["bench_price"].iloc[0]).values
    nav_df["沪深300"] = (bench["alt_price"]
                        / bench["alt_price"].iloc[0]).values
    nav_df.to_csv(OUTPUT_DIR / "backtest_nav.csv", encoding="utf-8-sig")

    plot_models = list(MODELS)
    if canon is not None:
        plot_models.insert(0, CANONICAL_MODEL)
    plot_comparison(results, bench["bench_price"], "中证500", plot_models)
    plot_excess(results, b_main, plot_models)

    results["performance"] = perf
    results["bench"] = bench
    results["convention"] = conv
    print("\n回测绩效（超额、IR、超额回撤、TE 均相对中证500）：")
    print(perf.round(4).to_string())
    if len(conv):
        print("\n主模型：毛/净 × 价格/全收益 基准口径：")
        print(conv.round(4).to_string(index=False))
    return results


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from factors import prepare
    run_backtest(prepare())

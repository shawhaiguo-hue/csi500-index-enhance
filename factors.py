# -*- coding: utf-8 -*-
"""因子构建与单因子检验（中证500 指数增强版）。

股票池：中证500 当前成分（沪深合并，见 `download_csi500.py`）。
基准：中证500 指数（benchmark.csv）；沪深300 仅作对照行。

因子集（全部月频，避开高频量价）
--------------------------------
    价值 BP        1/PB（PB 由 point-in-time 每股净资产算出）
    质量 ROE       净资产收益率（最新已披露报告）
    成长 Growth    净利润同比与营收同比的截面 rank 均值
    反转 Reversal  过去 60 日收益取负
    流动性 Liquidity  过去 60 日平均换手取负
    低波 LowVol    过去 60 日日收益标准差取负
    规模 MV        ln(流通市值)，**只作中性化目标与对照，不进 alpha**

中性化流水线（公募指增的风控核心）
----------------------------------
原始因子 → MAD 缩尾 + 截面 Z → **行业中性化（申万一级，去组内均值）**
        → **市值中性化（对 lnMV 截面回归取残差）** → 再 Z 标准化

这样每个 alpha 因子的行业与市值暴露都接近 0，组合层面的偏离只来自选股，
跟踪误差才有希望落进公募指增的 3%~8% 区间。

注意：`factor_test` 内部把第 t 行因子与第 t+1 行收益配对，因此收益表
直接用月末价格的 pct_change，不要再提前 shift。
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from config import CFG, DATA_DIR, FIELDS, OUTPUT_DIR, ROOT

# 课程工具包（data_io/、utils/）与代码同级，需要把项目根加进 sys.path
sys.path.insert(0, str(ROOT))

from data_io import load_data_all                               # noqa: E402
from utils.data_standardize import preprocess                   # noqa: E402
from utils.utils import industry_neutral, market_cap_neutral    # noqa: E402
from utils.FactorTest import factor_test                        # noqa: E402

from industry import industry_snapshot                          # noqa: E402


class _SnapshotIndustryNeutral(industry_neutral):
    """行业中性化用**当前分类快照**，而非按 in_date 的时点过滤。

    申万 in_date 是建档日不是变更日，2021 批量调整后早年股票会整段"无行业"，
    因子被置 NaN、组合只能买到指数的 2/3。行业是慢变量，快照回填是标准近似。
    """

    def __init__(self, ind: str = "l1_code"):
        self.industry = industry_snapshot(ind)
        self.ind = ind

# 候选 alpha 因子（规模因子另列，只做中性化目标与对照）
ALPHA_CANDIDATES = ["BP", "ROE", "Growth", "Reversal", "Liquidity", "LowVol"]
DIAG_FACTORS = ["MV", "Momentum"]           # 只做诊断/对照，不进组合


# --------------------------------------------------------------------------- #
# 数据载入与股票池
# --------------------------------------------------------------------------- #
def load_daily(cfg=CFG) -> dict[str, pd.DataFrame]:
    """载入日度宽表 + 月频财务面板（沪深合并，500 成分）。"""
    daily = {f: load_data_all(f, cfg.load_start, cfg.end) for f in FIELDS}
    fin_panels = ["roe", "yoyni", "yoyrev", "bvps", "gpm", "total_assets",
                  "asset_turnover", "accrual", "debt_ratio", "roe_std"]
    for f in fin_panels:
        try:
            daily[f] = load_data_all(f, cfg.load_start, cfg.end)
        except FileNotFoundError:
            # 质量因子面板由扩展后的 download_csi500 --step fin + assemble 生成；
            # 未生成时整体降级（相关因子为 NaN，三道门会如实判「不可用」）。
            print(f"  ⚠ 缺少财务面板 {f}.csv，相关因子全为 NaN"
                  f"（需重跑 download_csi500 --step fin 与 assemble）")
            daily[f] = pd.DataFrame(index=daily["close"].index,
                                    columns=daily["close"].columns,
                                    dtype=float)
    return daily


def load_universe() -> pd.DataFrame:
    """中证500 成分名单（ts_code 为索引）。"""
    con = pd.read_csv(DATA_DIR / "csi500_constituents.csv", encoding="utf-8-sig")
    return con.set_index("ts_code")


def load_membership(cfg=CFG) -> pd.DataFrame | None:
    """point-in-time 成分掩码（日期 × ts_code 的 bool 矩阵）。

    来源 `csi500_membership.csv`：baostock `query_zz500_stocks(date=...)`
    按月查询的真实成分名单（2019-12 起 73 期），而非「拿最新 500 只覆盖
    全历史」——后者会让幸存者偏差污染回测（退市/被调出的股票被整体剔除）。

    `cfg.use_pit_membership=False` 或文件不存在时返回 None，调用方退化为原做法
    （仅用于 `pit_ablation.py` 的披露口径）。
    """
    if not getattr(cfg, "use_pit_membership", True):
        return None
    f = DATA_DIR / "csi500_membership.csv"
    if not f.exists():
        return None
    m = pd.read_csv(f, encoding="utf-8-sig", dtype=str)
    # baostock 代码 sh.600006 -> 面板列名 600006.SH
    m["ts_code"] = m["code"].str[3:] + "." + m["code"].str[:2].str.upper()
    m["date"] = pd.to_datetime(m["date"])
    m = m.drop_duplicates(["date", "ts_code"])
    return (m.assign(in_index=True)
            .pivot(index="date", columns="ts_code", values="in_index")
            .eq(True))


def pit_audit(prep: dict) -> pd.DataFrame | None:
    """量化「补历史成分」到底改变了什么（供报告披露，非选择依据）。

    对每期给出：真实成分数、其中有行情 / 过流动性门槛的数量、以及相对
    「拿当前 500 只回填全历史」的两种误差——
      多收：当期不是成分、但今天在名单里（幸存者，被旧做法错误纳入）
      漏掉：当期是成分、但今天已不在名单里（被调出/退市，被旧做法丢弃）
    """
    mem = load_membership()
    if mem is None:
        return None
    dates, cols = prep["dates"], prep["valid"].columns
    # 全量成分（不受当前样本的 498 只限制），按调仓日取最近一期
    mem_me = (mem.reindex(index=mem.index.union(dates)).ffill().bfill()
              .reindex(index=dates))
    cur = set(load_universe().index)
    has = prep["price"].reindex(columns=cols).notna()
    rows = []
    for d in dates:
        m_t = set(mem_me.columns[mem_me.loc[d].fillna(False).to_numpy()])
        rows.append({
            "日期": d.date(),
            "真实成分数": len(m_t),
            "有行情": len(m_t & set(cols[has.loc[d].to_numpy()])),
            "过流动性门槛": int(prep["valid"].loc[d].sum()),
            "与当前名单重合": len(m_t & cur),
            "旧做法多收(幸存者)": len(cur - m_t),
            "旧做法漏掉(被调出)": len(m_t - cur),
        })
    return pd.DataFrame(rows)


def month_end_dates(price: pd.DataFrame, cfg=CFG) -> pd.DatetimeIndex:
    """每个自然月的最后一个交易日，且不早于 bt_start。"""
    dates = pd.DatetimeIndex(
        pd.Series(price.index).groupby(price.index.to_period("M")).max())
    return dates[dates >= cfg.bt_start]


def build_valid_mask(daily: dict[str, pd.DataFrame], dates: pd.DatetimeIndex,
                     columns: pd.Index, cfg=CFG) -> pd.DataFrame:
    """月末可交易股票池。

    条件：有成交（vol>0）、上市满 min_listed_days、单日成交额达标、
    **20 日均成交额达标**（后者是容量的第一性约束，见 config.min_adv）。
    **不做 ST 过滤**：中证500 指数编制规则本身剔除 ST/*ST 股票，
    进入成分名单的股票在该期间内基本不含 ST；报告里如实说明这一点。
    行业分类缺失的股票会在中性化环节自然变成 NaN，不参与选股。
    """
    # 优先用覆盖「历史并集 994 只」的上市信息；缺失时退回当前 500 只的表
    basic_f = DATA_DIR / "csi500_stock_basic_pit.csv"
    if not basic_f.exists():
        basic_f = DATA_DIR / "csi500_stock_basic.csv"
    info = pd.read_csv(basic_f, dtype=str)
    ipo_date = pd.to_datetime(info.set_index("ts_code")["ipoDate"],
                              errors="coerce")

    # 20 日均成交额（千元）：用均量而非单日快照，避免月末单日放量的噪声
    adv = daily["amount"].rolling(20, min_periods=10).mean().reindex(dates)

    panel = pd.concat(
        {name: daily[name].reindex(dates).stack(future_stack=True)
         for name in ["amount", "vol"]},
        axis=1,
    ).rename_axis(["date", "code"]).reset_index()
    panel["listed_days"] = (panel["date"] - panel["code"].map(ipo_date)).dt.days
    panel["tradable"] = (panel["vol"] > 0).fillna(False).astype(int)

    adv_long = pd.DataFrame({
        "date": adv.index.repeat(adv.shape[1]),
        "code": np.tile(adv.columns.to_numpy(), len(adv)),
        "adv20": adv.to_numpy().ravel(),
    })
    panel = panel.merge(adv_long, on=["date", "code"], how="left")

    filtered = panel[
        (panel["tradable"] == 1)
        & (panel["listed_days"] >= cfg.min_listed_days)
        & (panel["amount"] >= cfg.min_amount)
        & (panel["adv20"] >= cfg.min_adv)
    ].copy()
    valid = (filtered.assign(in_pool=True)
             .pivot(index="date", columns="code", values="in_pool")
             .reindex(index=dates, columns=columns).eq(True))

    # point-in-time 成分约束：只在「当期确实是指数成分」的股票里选股。
    # 成分日期是**自然月月末**（baostock），调仓日是**交易日月末**，两者不重合，
    # 故先在并集索引上 ffill 取「该日之前最近一期的名单」，再收回调仓日索引。
    mem = load_membership(cfg)
    if mem is not None:
        mem_me = (mem.reindex(index=mem.index.union(dates), columns=columns)
                  .ffill().bfill()
                  .reindex(index=dates, columns=columns)
                  .fillna(False).astype(bool))
        valid = valid & mem_me
    return valid


# --------------------------------------------------------------------------- #
# 因子构建
# --------------------------------------------------------------------------- #
def build_raw_factors(daily: dict[str, pd.DataFrame],
                      dates: pd.DatetimeIndex, cfg=CFG) -> dict[str, pd.DataFrame]:
    """构造全部原始因子（日度宽表；财务因子为月频，对齐到 dates）。"""
    price = daily["close"] * daily["adj_factor"]          # 复权价
    ret = price.pct_change(fill_method=None)
    win = cfg.price_window

    raw = {
        "BP": 1 / daily["pb"].where(daily["pb"] > 0),
        "MV": np.log(daily["circ_mv"].where(daily["circ_mv"] > 0)),
        # 对照用：120 日动量
        "Momentum": price / price.shift(cfg.momentum_window) - 1,
        # 反转：过去 60 日收益取反（窗口拉长比 21 日更降换手）
        "Reversal": -(price / price.shift(win) - 1),
        # 低换手：过去 60 日**平均**换手取反（用均值而非单日快照，抗噪声）
        "Liquidity": -daily["turnover_rate"].rolling(
            win, min_periods=win // 2).mean(),
        # 低波动：过去 60 日日收益标准差取反
        "LowVol": -ret.rolling(win, min_periods=win // 2).std(),
    }

    # ---- 财务因子（月频，已按监管披露时限滞后）----
    roe = daily["roe"].reindex(dates)
    yoyni = daily["yoyni"].reindex(dates)
    yoyrev = daily["yoyrev"].reindex(dates)
    raw["ROE"] = roe
    # 成长：两个同比指标各取截面 rank 再平均，避免量纲差异
    raw["Growth"] = 0.5 * yoyni.rank(axis=1, pct=True) \
        + 0.5 * yoyrev.rank(axis=1, pct=True)
    # 单独保留，供检验时看谁更有效
    raw["YOYNI"] = yoyni
    raw["YOYREV"] = yoyrev

    # ---- 质量类因子（2026-11 扩库）----
    # 方向约定沿用上面：因子值越大 = 越好（中性化与 rank 合成不再另加符号）。
    # 1) 应计质量：经营现金净流量 / 净利润。>1 表示利润有现金支撑；高应计
    #    （利润多、现金少）的公司未来收益更差（Sloan 1996 的方向）。
    #    接口没有绝对净利润，故用现成比率；极端值由 preprocess 的 MAD 缩尾处理。
    raw["Accrual"] = daily["accrual"].reindex(dates) / 100.0
    # 2) 资产周转率：营收 / 总资产，衡量资产使用效率（DuPont 第二维）。
    raw["AssetTurn"] = daily["asset_turnover"].reindex(dates)
    # 3) Gross Profitability（Novy-Marx 2013）：毛利 / 总资产。
    #    =(毛利/营收)×(营收/总资产)= 毛利率 × 资产周转率，两项接口都有。
    raw["GrossProf"] = (daily["gpm"].reindex(dates) / 100.0
                        * daily["asset_turnover"].reindex(dates))
    # 4) 盈利稳定性：最近 8 个报告期 ROE 的标准差取负（越稳越好）。
    raw["ROEStab"] = -daily["roe_std"].reindex(dates)
    # 财务杠杆：检验用对照，不预设它会进组合。
    raw["DebtRatio"] = daily["debt_ratio"].reindex(dates)
    return raw


def neutralize_pipeline(raw_m: dict[str, pd.DataFrame],
                        ind: str = "l1_code") -> dict[str, pd.DataFrame]:
    """行业中性化 → 市值中性化 → 标准化。

    规模因子 MV 本身不做中性化（它就是中性化变量），只做缩尾标准化。
    """
    ind_neut = _SnapshotIndustryNeutral(ind)
    size_neut = market_cap_neutral(raw_m["MV"])

    out = {}
    for name, fac in raw_m.items():
        z = preprocess(fac)                       # MAD 缩尾 + Z
        if name in ("MV",):
            out[name] = z
            continue
        z = ind_neut(z, standardize=False)        # 去掉行业均值
        z = size_neut(z, standardize=False)       # 去掉 lnMV 的线性暴露
        out[name] = preprocess(z)                 # 再标准化，量纲统一
    return out


def prepare(cfg=CFG) -> dict:
    """一站式准备：数据、月末日期、收益、股票池、中性化后因子。"""
    daily = load_daily(cfg)
    price = daily["close"] * daily["adj_factor"]
    dates = month_end_dates(price, cfg)
    raw = build_raw_factors(daily, dates, cfg)
    valid = build_valid_mask(daily, dates, price.columns, cfg)

    # 截到月末并按股票池过滤
    raw_m = {
        name: x.reindex(dates).reindex(columns=price.columns).where(valid)
        .replace([np.inf, -np.inf], np.nan)
        for name, x in raw.items()
    }
    # factor_test 内部 t 因子配 t+1 收益
    returns = price.reindex(dates).pct_change(fill_method=None)

    factors = neutralize_pipeline(raw_m, cfg.industries)
    return {"daily": daily, "price": price, "dates": dates,
            "returns": returns, "raw_monthly": raw_m,
            "raw": raw, "valid": valid, "factors": factors,
            "universe": load_universe()}


# --------------------------------------------------------------------------- #
# 单因子检验
# --------------------------------------------------------------------------- #
def _factor_stats(result: dict, dates: pd.DatetimeIndex, name: str) -> dict:
    """把一个 factor_test 结果压缩成一行统计（首行为占位，需 [1:]）。"""
    rank_ic = pd.Series(result["Rank_IC"][1:], index=dates[1:]).dropna()
    pearson_ic = pd.Series(result["Normal_IC"][1:], index=dates[1:]).dropna()
    group_returns = pd.DataFrame(result["GroupRtn"][1:], index=dates[1:])
    long_short = group_returns.iloc[:, -1] - group_returns.iloc[:, 0]
    icir = rank_ic.mean() / rank_ic.std(ddof=1) if rank_ic.std(ddof=1) else np.nan
    return {
        "因子": name,
        "Pearson IC": pearson_ic.mean(),
        "Rank IC": rank_ic.mean(),
        "Rank IC标准差": rank_ic.std(ddof=1),
        "ICIR": icir,
        "p+": (rank_ic > 0).mean(),
        "多空月均收益": long_short.mean(),
        "多空月收益标准差": long_short.std(ddof=1),
        "多空期末净值": (1 + long_short).prod(),
    }


def run_single_factor_tests(prep: dict, cfg=CFG,
                            names=None) -> pd.DataFrame:
    """对指定因子逐一做 IC/五档/多空检验并落盘，返回统计表。"""
    factors, returns, dates = prep["factors"], prep["returns"], prep["dates"]
    names = names or list(factors.keys())

    rows, results = [], {}
    for name in names:
        result = factor_test(factors[name], returns, NumOfGroup=5,
                             DispFlag=False, PlotFlag=True, comsn=0,
                             name=name, save_path=str(OUTPUT_DIR))
        results[name] = result
        rows.append(_factor_stats(result, dates, name))

    stats = pd.DataFrame(rows)
    stats.to_csv(OUTPUT_DIR / "factor_stats.csv", index=False,
                 encoding="utf-8-sig")
    prep["factor_results"] = results
    print("\n各因子 IC 与多空组合（行业+市值中性化之后）：")
    print(stats.round(4).to_string(index=False))
    return stats


if __name__ == "__main__":
    p = prepare()
    run_single_factor_tests(p)

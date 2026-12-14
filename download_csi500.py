# -*- coding: utf-8 -*-
"""Phase 0：下载「中证500」成分股日线与财报，把股票池从沪市扩到沪深两市。

为什么要单独写一个脚本
----------------------
现有 `E:/quant/data/*_sh.csv` 只有沪市 2392 只，而中证500 成分横跨沪深两市
（当前成分 SH 279 / SZ 221），不补深市就无法在真实成分池里做指增。
另外，指增要求基本面因子（质量、成长），本地没有任何财报数据。

数据源选择（实测决定，不是拍脑袋）
----------------------------------
1. **成分名单 + 上市日期**：baostock。
   `query_zz500_stocks()` 一次返回 500 只；`query_stock_basic()` 一次返回全市场
   9032 只含 ipoDate。两条都能一次拿全，稳。
2. **日线**：akshare 的 Sina 接口 `stock_zh_a_daily`（"sh600000" 格式）。
   一次调用返回 2015-2025 全历史，字段含 close / volume / amount /
   **outstanding_share（流通股本）** / turnover / 后复权价。
   **实测：与现有沪市 `close_sh` / `amount_sh` / `turnover_rate_sh` 逐位一致，
   `circ_mv_sh` = outstanding_share × close 也逐位一致**，说明现有沪市数据本就是
   Sina 源，两市从此同源同口径。
3. **财报**：akshare 的 Sina 接口 `stock_financial_analysis_indicator`。
   一次调用返回该股全部报告期（2017 起），含净资产收益率、净利润增长率、
   主营业务收入增长率、每股净资产。实测净利润增长率与 baostock YOYNI 完全一致
   （-4.1912% vs -4.1912%）。

   为什么不用 baostock 取财报：`query_profit_data` 只能按「单季」调用
   （500 只 × 36 季 = 18000 次），实测被限流到 8~10 秒/次，且 `rs.next()`
   会直接挂死。Sina 接口一次拿全历史，500 次调用约 15 分钟。

口径约定
--------
    close          不复权收盘价
    adj_factor     后复权/不复权        = close_hfq ÷ close
    amount         成交额(千元)          = Sina amount(元) ÷ 1000
    vol            成交量(手)            = Sina volume(股) ÷ 100
    turnover_rate  换手率(%)            = Sina turnover(小数) × 100
    circ_mv        流通市值(万元)        = close × outstanding_share ÷ 1e4
    pb             市净率                = close ÷ 每股净资产(最新已披露报告)
    roe            净资产收益率(%)       = 最新已披露报告
    yoyni/yoyrev   净利/营收同比(%)       = 最新已披露报告

**市值用流通市值而非总市值**：Sina 只提供流通股本，无总股本；流通市值是
A 股多因子研究里最常用的规模代理变量，且沪深两市严格同源。报告里如实写。

**财报的可得日**：Sina 只给报告期（statDate），没有披露日 pubDate，因此按
监管披露时限保守滞后——Q1 次年 5/1、Q2 9/1、Q3 11/1、年报次年 5/1。
只用当日已经「按规则必须披露完」的数据，规避前视偏差。

用法
----
    python download_csi500.py --step all       # 全流程（约 40 分钟，可断点续传）
    python download_csi500.py --step tri       # 中证500 全收益指数（H00905）
    python download_csi500.py --step daily     # 只下日线
    python download_csi500.py --step fin       # 只下财报
    python download_csi500.py --step assemble  # 只汇总（不联网）
    --force 忽略缓存重下
"""
from __future__ import annotations

import argparse
import os
import socket
import time
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

# akshare 内部请求不带 timeout，Sina 偶发不响应会让进程永久挂住。
# 用全局 socket 超时兜底：超时抛异常，由 _retry 重试 / 跳过。
socket.setdefaulttimeout(20)

# 数据目录：默认写在本机 E:/quant/data，换机器时用环境变量 QUANT_DATA_DIR 覆盖，
# 或直接改这一行的默认值。目录下所有面板都由这里的下载结果派生。
DATA = Path(os.environ.get("QUANT_DATA_DIR", "E:/quant/data"))
CACHE = DATA / "_raw_csi500"
CACHE_DAILY, CACHE_FIN = CACHE / "daily", CACHE / "fin"

START, END = "20150101", "20251231"
INDEX_CODE = "sh.000905"
# 中证500 **全收益**指数（H00905）：把成分股现金分红再投资，是业绩比较
# 基准的正确口径。价格指数（benchmark.csv）不含分红，用它算超额会把
# 分红收益算成 alpha——两种口径必须在结果里同时披露（见 README「基准口径」）。
TRI_INDEX_CODE = "H00905"

# Sina 财务接口里要保留的列（其余 80 列不用）
FIN_KEEP = {
    "日期": "statDate",
    "净资产收益率(%)": "roe",
    "加权净资产收益率(%)": "roe_w",
    "净利润增长率(%)": "yoyni",
    "主营业务收入增长率(%)": "yoyrev",
    "每股净资产_调整后(元)": "bvps_adj",
    "每股净资产_调整前(元)": "bvps_raw",
    "销售毛利率(%)": "gpm",
    # ---- 质量类因子所需的原始字段（2026-11 扩库）----
    # 总资产：Sloan 应计的标准化分母；也是 Gross Profitability 的分母。
    "总资产(元)": "total_assets",
    # 资产周转率：DuPont 第二维，衡量资产使用效率。
    "总资产周转率(次)": "asset_turnover",
    # 经营现金净流量 / 净利润：应计质量的近似（>1 表示利润有现金支撑）。
    # 接口没有绝对口径的净利润(元)，故用现成的比率，见 README 因子定义。
    "经营现金净流量与净利润的比率(%)": "ocf_ni_ratio",
    # 资产负债率：质量/财务风险对照因子（检验用，未必进组合）。
    "资产负债率(%)": "debt_ratio",
}

# 报告期 -> 该报告期数据「一定已披露」的日期（监管时限）
AVAIL_LAG_DAYS = {1: (5, 1), 2: (9, 1), 3: (11, 1), 4: (5, 1)}   # Q4 次年 5/1


def to_bs(code_std: str) -> str:
    num, mkt = code_std.split(".")
    return f"{mkt.lower()}.{num}"


def to_std(code_bs: str) -> str:
    mkt, num = code_bs.split(".")
    return f"{num}.{mkt.upper()}"


def to_sina(code_std: str) -> str:
    num, mkt = code_std.split(".")
    return f"{mkt.lower()}{num}"


def log(msg: str) -> None:
    print(msg, flush=True)


def _retry(fn, *a, tries: int = 3, wait: float = 2.0, **kw):
    """调用 fn，失败/超时重试；全部失败则抛最后一次异常。"""
    last = None
    for i in range(tries):
        try:
            return fn(*a, **kw)
        except Exception as e:                    # noqa: BLE001
            last = e
            if i < tries - 1:
                time.sleep(wait * (i + 1))
    raise last


# --------------------------------------------------------------------------
# Step 1: 指数核验
# --------------------------------------------------------------------------
def step_index() -> None:
    import baostock as bs
    bs.login()
    rs = bs.query_history_k_data_plus(INDEX_CODE, "date,close",
                                      start_date="2015-01-01",
                                      end_date="2025-12-31",
                                      frequency="d", adjustflag="3")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    bs.logout()
    idx = pd.DataFrame(rows, columns=["date", "close"])
    idx["date"] = pd.to_datetime(idx["date"])
    idx["close"] = pd.to_numeric(idx["close"], errors="coerce")
    idx = idx.dropna().set_index("date")
    idx.to_csv(DATA / "csi500_index.csv", encoding="utf-8-sig")

    bm = pd.read_csv(DATA / "benchmark.csv", index_col=0, encoding="utf-8-sig")
    bm.index = pd.to_datetime(bm.index)
    bm = bm.iloc[:, 0]
    common = idx.index.intersection(bm.index)
    err = ((idx.loc[common, "close"] - bm.loc[common]) / bm.loc[common]).abs()
    log(f"  [index] 000905 {len(idx)} 个交易日；与 benchmark.csv 重叠 {len(common)} 天，"
        f"最大相对误差 {err.max():.6%}")
    log("          => benchmark.csv 确认即中证500（000905）" if err.max() < 1e-4
        else "          => 与 benchmark.csv 不一致，以 000905 为准")


def step_tri(force: bool = False) -> None:
    """中证500 全收益指数（H00905）日线，供「基准口径」对照。

    中证指数公司的接口只向后提供约若干年的历史；H00905 从 2019-12 起
    覆盖回测全程，够用。写出 `date,close` 两列，格式与 benchmark.csv 一致，
    这样 `backtest._load_index_close` 可以直接读。
    """
    out = DATA / "csi500_total_return.csv"
    if out.exists() and not force:
        log(f"  [tri] {out.name} 已存在，跳过（--force 重下）")
        return
    import akshare as ak
    df = _retry(ak.stock_zh_index_hist_csindex, symbol=TRI_INDEX_CODE,
                start_date=START, end_date=END)
    if df is None or df.empty:
        log("  [tri] ⚠ 未取到 H00905 数据，基准口径对照将不可用")
        return
    df = df.rename(columns={"日期": "date", "收盘": "close"})
    df = df[["date", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna().sort_values("date")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    log(f"  [tri] 全收益指数 H00905：{len(df)} 个交易日，"
        f"{df.date.iloc[0].date()} ~ {df.date.iloc[-1].date()} -> {out.name}")


# --------------------------------------------------------------------------
# Step 2: 成分名单
# --------------------------------------------------------------------------
def step_constituents() -> pd.DataFrame:
    import baostock as bs
    bs.login()
    rs = bs.query_zz500_stocks()
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    bs.logout()
    con = pd.DataFrame(rows, columns=rs.fields)
    con["bs_code"] = con["code"]
    con["ts_code"] = con["code"].map(to_std)
    con["sina"] = con["ts_code"].map(to_sina)
    con = con.rename(columns={"updateDate": "update_date", "code_name": "name"})
    con = con[["ts_code", "bs_code", "sina", "name", "update_date"]]
    con.to_csv(DATA / "csi500_constituents.csv", index=False, encoding="utf-8-sig")
    n_sh = int(con.ts_code.str.endswith(".SH").sum())
    log(f"  [constituents] {len(con)} 只  SH {n_sh} / SZ {len(con) - n_sh}  "
        f"名单日期 {con.update_date.iloc[0]}")
    return con


# --------------------------------------------------------------------------
# Step 3: 上市日期（baostock 一次拿全市场）
# --------------------------------------------------------------------------
def step_basic(con: pd.DataFrame, force: bool = False) -> None:
    out = DATA / "csi500_stock_basic.csv"
    if out.exists() and not force:
        log(f"  [basic] {out.name} 已存在，跳过（--force 重下）")
        return
    import baostock as bs
    bs.login()
    rs = bs.query_stock_basic()
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    bs.logout()
    allb = pd.DataFrame(rows, columns=["code", "code_name", "ipoDate",
                                       "outDate", "type", "status"])
    allb["ts_code"] = allb["code"].map(to_std)
    bb = allb[allb.ts_code.isin(set(con.ts_code))].copy()
    bb.to_csv(out, index=False, encoding="utf-8-sig")
    log(f"  [basic] {out.name} 覆盖成分 {len(bb)}/{len(con)} 只")


# --------------------------------------------------------------------------
# Step 4: 日线（Sina）
# --------------------------------------------------------------------------
def fetch_daily(code_std: str) -> pd.DataFrame:
    import akshare as ak
    sym = to_sina(code_std)
    raw = _retry(ak.stock_zh_a_daily, symbol=sym, start_date=START,
                 end_date=END, adjust="")
    if raw is None or raw.empty:
        return pd.DataFrame()
    hfq = _retry(ak.stock_zh_a_daily, symbol=sym, start_date=START,
                 end_date=END, adjust="hfq")
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.set_index("date")
    if hfq is not None and not hfq.empty:
        hfq["date"] = pd.to_datetime(hfq["date"])
        raw["close_hfq"] = hfq.set_index("date")["close"].reindex(raw.index)
    else:
        raw["close_hfq"] = np.nan
    return raw[["open", "high", "low", "close", "volume", "amount",
                "outstanding_share", "turnover", "close_hfq"]]


def step_daily(con: pd.DataFrame, force: bool = False) -> None:
    CACHE_DAILY.mkdir(parents=True, exist_ok=True)
    codes = con.ts_code.tolist()
    t0, done = time.time(), 0
    for i, code in enumerate(codes, 1):
        f = CACHE_DAILY / f"{code}.csv"
        if f.exists() and not force and f.stat().st_size > 200:
            continue
        try:
            d = fetch_daily(code)
        except Exception as e:
            log(f"    ! {code} 日线失败 {type(e).__name__}: {e}")
            d = pd.DataFrame()
        if not d.empty:
            d.to_csv(f, encoding="utf-8-sig")
        done += 1
        time.sleep(0.12)
        if i % 20 == 0 or i == len(codes):
            el = time.time() - t0
            eta = el / max(done, 1) * (len(codes) - i) / 60 if done else 0
            log(f"    daily {i}/{len(codes)}  已用 {el/60:.1f} 分  剩余约 {eta:.0f} 分")


# --------------------------------------------------------------------------
# Step 5: 财报（Sina）
# --------------------------------------------------------------------------
def fetch_fin(code_std: str) -> pd.DataFrame:
    import akshare as ak
    num = code_std.split(".")[0]
    df = _retry(ak.stock_financial_analysis_indicator, symbol=num,
                start_year="2016")
    if df is None or df.empty:
        return pd.DataFrame()
    keep = {k: v for k, v in FIN_KEEP.items() if k in df.columns}
    df = df[list(keep)].rename(columns=keep)
    df["statDate"] = pd.to_datetime(df["statDate"], errors="coerce")
    df = df.dropna(subset=["statDate"]).sort_values("statDate")
    return df


def step_fin(con: pd.DataFrame, force: bool = False) -> None:
    CACHE_FIN.mkdir(parents=True, exist_ok=True)
    codes = con.ts_code.tolist()
    t0, done = time.time(), 0
    for i, code in enumerate(codes, 1):
        f = CACHE_FIN / f"{code}.csv"
        if f.exists() and not force and f.stat().st_size > 50:
            # 扩库后旧缓存缺新列 → 视为未下过（与 download_pit.missing 同口径）
            try:
                head = set(pd.read_csv(f, nrows=0,
                                       encoding="utf-8-sig").columns)
            except Exception:                     # noqa: BLE001
                head = set()
            if {"total_assets", "asset_turnover",
                    "ocf_ni_ratio"}.issubset(head):
                continue
        try:
            d = fetch_fin(code)
        except Exception as e:
            log(f"    ! {code} 财报失败 {type(e).__name__}: {e}")
            d = pd.DataFrame()
        if not d.empty:
            d.to_csv(f, encoding="utf-8-sig")
        done += 1
        time.sleep(0.12)
        if i % 20 == 0 or i == len(codes):
            el = time.time() - t0
            eta = el / max(done, 1) * (len(codes) - i) / 60 if done else 0
            log(f"    fin {i}/{len(codes)}  已用 {el/60:.1f} 分  剩余约 {eta:.0f} 分")


# --------------------------------------------------------------------------
# Step 6: 汇总
# --------------------------------------------------------------------------
def _write_panel(frames: dict, name: str) -> pd.DataFrame:
    if not frames:
        log(f"    ! {name}: 无数据")
        return pd.DataFrame()
    w = pd.concat(frames, axis=1).sort_index()
    w.index.name = "date"
    w.to_csv(DATA / f"{name}.csv", encoding="utf-8-sig")
    log(f"    {name}.csv  {w.shape[0]} 行 × {w.shape[1]} 列  "
        f"{w.index[0].date()} ~ {w.index[-1].date()}")
    return w


def _split_and_save(w: pd.DataFrame, name: str) -> None:
    """同时写沪/深两份，沿用 *_sh.csv / *_sz.csv 的命名习惯。"""
    for mkt in ["SH", "SZ"]:
        cols = [c for c in w.columns if c.endswith("." + mkt)]
        if cols:
            w[cols].to_csv(DATA / f"{name}_{mkt.lower()}.csv", encoding="utf-8-sig")


def assemble() -> None:
    # ---------------- 6.1 日线 ----------------
    files = sorted(CACHE_DAILY.glob("*.csv"))
    if not files:
        log("  [assemble] 日线缓存为空，请先跑 --step daily")
        return
    K = ["close", "open", "high", "low", "volume", "amount",
         "outstanding_share", "turnover", "adj_factor"]
    cols = {k: {} for k in K}
    for f in files:
        code = f.stem
        d = pd.read_csv(f, index_col=0, encoding="utf-8-sig")
        d.index = pd.to_datetime(d.index)
        cols["close"][code] = d["close"]
        cols["open"][code] = d["open"]
        cols["high"][code] = d["high"]
        cols["low"][code] = d["low"]
        cols["volume"][code] = d["volume"] / 100.0            # 股 -> 手
        cols["amount"][code] = d["amount"] / 1000.0           # 元 -> 千元
        cols["outstanding_share"][code] = d["outstanding_share"]
        cols["turnover"][code] = d["turnover"] * 100.0        # 小数 -> %
        cols["adj_factor"][code] = d["close_hfq"] / d["close"]
    close = _write_panel(cols["close"], "close")
    _write_panel(cols["open"], "open")
    _write_panel(cols["high"], "high")
    _write_panel(cols["low"], "low")
    vol = _write_panel(cols["volume"], "vol")
    amt = _write_panel(cols["amount"], "amount")
    _write_panel(cols["turnover"], "turnover_rate")
    _write_panel(cols["adj_factor"], "adj_factor")
    osh = _write_panel(cols["outstanding_share"], "float_share")

    # 流通市值（万元）
    circ = close * osh / 1e4
    circ.index.name = "date"
    circ.to_csv(DATA / "circ_mv.csv", encoding="utf-8-sig")
    log(f"    circ_mv.csv  {circ.shape[0]} 行 × {circ.shape[1]} 列")

    # ---------------- 6.2 财报长表 ----------------
    parts = []
    for f in sorted(CACHE_FIN.glob("*.csv")):
        d = pd.read_csv(f, encoding="utf-8-sig")
        if d.empty:
            continue
        d["ts_code"] = f.stem
        parts.append(d)
    if not parts:
        log("  [assemble] 财报缓存为空，跳过财务因子")
        return
    fin = pd.concat(parts, ignore_index=True)
    for c in ["total_assets", "asset_turnover", "ocf_ni_ratio", "debt_ratio"]:
        if c not in fin.columns:
            fin[c] = np.nan
    num_cols = ["roe", "roe_w", "yoyni", "yoyrev", "bvps_adj", "bvps_raw",
                "gpm", "total_assets", "asset_turnover", "ocf_ni_ratio",
                "debt_ratio"]
    for c in num_cols:
        if c in fin.columns:
            fin[c] = pd.to_numeric(fin[c], errors="coerce")
    fin["statDate"] = pd.to_datetime(fin["statDate"])
    fin = fin.sort_values(["ts_code", "statDate"]).reset_index(drop=True)

    # 可得日 = 该报告期按监管时限「一定已披露」的日期
    q = fin.statDate.dt.quarter
    yr = fin.statDate.dt.year + (q == 4).astype(int)
    mo = q.map({1: 5, 2: 9, 3: 11, 4: 5})          # Q4 归次年 5/1，故 yr 已 +1
    fin["availDate"] = pd.to_datetime(
        [pd.Timestamp(y, m, 1) for y, m in zip(yr, mo)])
    fin["roe_use"] = fin["roe"].fillna(fin.get("roe_w"))
    fin["bvps"] = fin["bvps_adj"].fillna(fin["bvps_raw"])
    # 盈利稳定性 = 最近 8 个报告期 ROE 的标准差（只回看、不包含未来）。
    # 因子方向取负（标准差越小越好），在 factors.build_raw_factors 里给符号。
    fin["roe_std"] = fin.groupby("ts_code")["roe_use"].transform(
        lambda s: s.rolling(8, min_periods=6).std())
    fin.to_csv(DATA / "csi500_financials.csv", index=False, encoding="utf-8-sig")
    log(f"    csi500_financials.csv  {fin.shape[0]} 行 × {fin.shape[1]} 列，"
        f"{fin.ts_code.nunique()} 只")

    # ---------------- 6.3 对齐到月末（point-in-time） ----------------
    cal = pd.read_csv(DATA / "trade_calendar.csv", index_col=0,
                      encoding="utf-8-sig")
    cal.index = pd.to_datetime(cal.index)
    month_end = pd.Series(cal.index, index=cal.index).groupby(
        [cal.index.year, cal.index.month]).max()
    me = pd.DatetimeIndex(sorted(set(month_end.values)))

    def to_monthly(field: str) -> pd.DataFrame:
        out = {}
        for code, g in fin.dropna(subset=[field]).groupby("ts_code"):
            g = g.sort_values("availDate")
            s = pd.Series(g[field].values, index=g["availDate"].values)
            s = s[~s.index.duplicated(keep="last")]
            out[code] = s.reindex(s.index.union(me)).ffill().reindex(me)
        return pd.DataFrame(out).reindex(me)

    roe = to_monthly("roe_use")
    yoyni = to_monthly("yoyni")
    yoyrev = to_monthly("yoyrev")
    bvps = to_monthly("bvps")
    gpm = to_monthly("gpm")
    total_assets = to_monthly("total_assets")
    asset_turnover = to_monthly("asset_turnover")
    accrual = to_monthly("ocf_ni_ratio")
    debt_ratio = to_monthly("debt_ratio")
    roe_std = to_monthly("roe_std")
    for w, nm in [(roe, "roe"), (yoyni, "yoyni"), (yoyrev, "yoyrev"),
                  (bvps, "bvps"), (gpm, "gpm"),
                  (total_assets, "total_assets"),
                  (asset_turnover, "asset_turnover"),
                  (accrual, "accrual"), (debt_ratio, "debt_ratio"),
                  (roe_std, "roe_std")]:
        _write_panel({c: w[c] for c in w.columns}, nm)
        _split_and_save(w, nm)

    # ---------------- 6.4 PB（point-in-time 每股净资产） ----------------
    mclose = close.reindex(me)
    common = [c for c in mclose.columns if c in bvps.columns]
    pb_m = mclose[common] / bvps[common].where(bvps[common] > 0)
    # 日频 PB：把月末 PB 前向填充到交易日（因子只在月末用，日频仅供展示）
    pb = pb_m.reindex(close.index).ffill()
    _write_panel({c: pb[c] for c in pb.columns}, "pb")
    _split_and_save(pb, "pb")

    # ---------------- 6.5 校验：与现有沪市数据对照 ----------------
    log("\n  [校验] Sina 重下 vs 现有沪市数据")
    for name, new in [("close", close), ("amount", amt), ("vol", vol)]:
        old_f = DATA / f"{name}_sh.csv"
        if not old_f.exists():
            continue
        old = pd.read_csv(old_f, index_col=0, encoding="utf-8-sig")
        old.index = pd.to_datetime(old.index)
        cc = [c for c in new.columns if c in old.columns]
        idx = new.index.intersection(old.index)
        a = new.loc[idx, cc].values
        b = old.loc[idx, cc].values
        m = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 0)
        rel = np.abs(a[m] - b[m]) / np.abs(b[m])
        log(f"    {name:8s} 可比 {m.sum():>10,} 个股票-日，"
            f"中位相对误差 {np.median(rel):.2e}，>1% 占比 {(rel>0.01).mean():.3%}")

    # 流通市值对照
    old_cm = DATA / "circ_mv_sh.csv"
    if old_cm.exists():
        old = pd.read_csv(old_cm, index_col=0, encoding="utf-8-sig")
        old.index = pd.to_datetime(old.index)
        cc = [c for c in circ.columns if c in old.columns]
        idx = circ.index.intersection(old.index)
        a = circ.loc[idx, cc].values
        b = old.loc[idx, cc].values
        m = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 0)
        rel = np.abs(a[m] - b[m]) / np.abs(b[m])
        log(f"    circ_mv  可比 {m.sum():>10,} 个股票-日，"
            f"中位相对误差 {np.median(rel):.2e}，>1% 占比 {(rel>0.01).mean():.3%}")

    # PB 合理性
    last = pb.iloc[-1].dropna()
    log(f"    pb 末值：中位 {last.median():.2f}，"
        f"5% 分位 {last.quantile(.05):.2f}，95% 分位 {last.quantile(.95):.2f}，"
        f"覆盖 {len(last)}/{len(close.columns)} 只")
    roe_last = roe.iloc[-1].dropna()
    log(f"    roe 末值：中位 {roe_last.median():.2f}%，覆盖 {len(roe_last)} 只")
    log(f"    yoyni 末值：中位 {yoyni.iloc[-1].dropna().median():.2f}%，"
        f"覆盖 {yoyni.iloc[-1].notna().sum()} 只")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", action="append", default=None,
                    choices=["index", "tri", "constituents", "basic", "daily",
                             "fin", "assemble", "all"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    steps = a.step or ["all"]
    if "all" in steps:
        steps = ["index", "tri", "constituents", "basic", "daily", "fin",
                 "assemble"]

    con = None
    if any(s != "assemble" for s in steps):
        log("  开始下载中证500 数据")
    if "index" in steps:
        step_index()
    if "tri" in steps:
        step_tri(a.force)
    if "constituents" in steps:
        con = step_constituents()
    if con is None and any(s in steps for s in ["basic", "daily", "fin"]):
        con = pd.read_csv(DATA / "csi500_constituents.csv", encoding="utf-8-sig")
    if "basic" in steps:
        step_basic(con, a.force)
    if "daily" in steps:
        step_daily(con, a.force)
    if "fin" in steps:
        step_fin(con, a.force)
    if "assemble" in steps:
        log("\n  [assemble] 汇总")
        assemble()
    log("\n  完成。")


if __name__ == "__main__":
    main()

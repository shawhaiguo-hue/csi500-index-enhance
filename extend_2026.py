# -*- coding: utf-8 -*-
"""把数据从 2025-12-31 增量扩展到 2026-10-31，用于真实样本外检验。

设计原则：**只增不改**。
  - 日线缓存：先拉 2025-12-01~2026-10-31，用重叠的 2025-12 行校验 close 与
    复权因子（close_hfq/close）逐位一致，再只 append 2026 的行；
  - 财务缓存：已含 2026 报告期，不重下；新成分股才补全历史；
  - 成分名单 / 交易日历 / 基准 / 全收益指数 / 沪深300：同样只 append 新日期。

跑完调用 download_csi500.assemble() 重建面板，并用「2025-12-31 之前的旧行」
的指纹校验历史没有被改动。

用法：python extend_2026.py [--check-only]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import akshare as ak

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import download_csi500 as dl  # noqa: E402

DATA = dl.DATA
CACHE_DAILY, CACHE_FIN = dl.CACHE_DAILY, dl.CACHE_FIN
OVERLAP_START = "20251201"
END = "20261031"
CUT = pd.Timestamp("2025-12-31")
BACKUP = DATA / "_backup_2025"

sys.stdout.reconfigure(encoding="utf-8")


def log(msg: str) -> None:
    print(msg, flush=True)


def _retry(fn, *a, tries: int = 4, wait: float = 2.0, **kw):
    last = None
    for i in range(tries):
        try:
            return fn(*a, **kw)
        except Exception as e:                    # noqa: BLE001
            last = e
            if i < tries - 1:
                time.sleep(wait * (i + 1))
    raise last


# --------------------------------------------------------------------------- #
# 1. 日线缓存：增量 append
# --------------------------------------------------------------------------- #
def _daily_range(code: str, start: str, end: str) -> pd.DataFrame:
    num, mkt = code.split(".")
    sym = mkt.lower() + num
    raw = _retry(ak.stock_zh_a_daily, symbol=sym, start_date=start,
                 end_date=end, adjust="")
    if raw is None or raw.empty:
        return pd.DataFrame()
    hfq = _retry(ak.stock_zh_a_daily, symbol=sym, start_date=start,
                 end_date=end, adjust="hfq")
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.set_index("date")
    if hfq is not None and not hfq.empty:
        h = pd.to_datetime(hfq["date"])
        raw["close_hfq"] = hfq.set_index(h)["close"].reindex(raw.index)
    else:
        raw["close_hfq"] = np.nan
    return raw[["open", "high", "low", "close", "volume", "amount",
                "outstanding_share", "turnover", "close_hfq"]]


def extend_daily(code: str) -> tuple[str, str]:
    f = CACHE_DAILY / f"{code}.csv"
    if not f.exists():
        new = _daily_range(code, "20150101", END)
        if new.empty:
            return code, "new-empty"
        new.to_csv(f, encoding="utf-8-sig")
        return code, f"new {len(new)}"

    old = pd.read_csv(f, index_col=0, encoding="utf-8-sig")
    old.index = pd.to_datetime(old.index)
    if old.index.max() >= pd.Timestamp("2026-10-29"):
        return code, "skip"

    new = _daily_range(code, OVERLAP_START, END)
    if new.empty:
        return code, "empty"

    common = old.index.intersection(new.index)
    if len(common):
        rel_c = (new.loc[common, "close"] /
                 old.loc[common, "close"] - 1).abs()
        old_adj = old.loc[common, "close_hfq"] / old.loc[common, "close"]
        new_adj = new.loc[common, "close_hfq"] / new.loc[common, "close"]
        rel_a = (new_adj / old_adj - 1).abs()
        ok_c = float(np.nanmax(rel_c.to_numpy())) if rel_c.notna().any() else 0.0
        ok_a = float(np.nanmax(rel_a.to_numpy())) if rel_a.notna().any() else 0.0
        if ok_c > 1e-6 or ok_a > 1e-6:
            return code, f"MISMATCH close={ok_c:.2e} adj={ok_a:.2e}"
    else:
        ok_c = ok_a = float("nan")

    add = new[new.index > CUT]
    out = pd.concat([old, add]).sort_index()
    out = out[~out.index.duplicated(keep="first")]
    out.to_csv(f, encoding="utf-8-sig")
    return code, f"ok +{len(add)}"


def extend_all_daily(codes: list[str], workers: int = 6) -> None:
    todo = sorted(codes)
    log(f"[daily] {len(todo)} 只（{workers} 线程）")
    t0, done, bad = time.time(), 0, []
    lock = __import__("threading").Lock()

    def one(c: str) -> None:
        nonlocal done
        try:
            code, msg = extend_daily(c)
        except Exception as e:                    # noqa: BLE001
            code, msg = c, f"ERR {type(e).__name__}: {e}"
        if msg.startswith(("MISMATCH", "ERR", "new-empty")):
            bad.append((code, msg))
        with lock:
            done += 1
            if done % 50 == 0 or done == len(todo):
                el = time.time() - t0
                eta = el / max(done, 1) * (len(todo) - done) / 60
                log(f"    {done}/{len(todo)}  已用 {el/60:.1f} 分  剩余约 {eta:.0f} 分")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    log(f"[daily] 完成；异常/空 {len(bad)} 只")
    for c, m in bad[:30]:
        log(f"    ! {c} {m}")


# --------------------------------------------------------------------------- #
# 2. 成分名单 / 日历 / 基准 / TRI / 沪深300：append
# --------------------------------------------------------------------------- #
def _backup(name: str) -> None:
    BACKUP.mkdir(parents=True, exist_ok=True)
    src, dst = DATA / name, BACKUP / name
    if src.exists() and not dst.exists():
        import shutil
        shutil.copy2(src, dst)


def extend_membership() -> list[str]:
    _backup("csi500_membership.csv")
    m = pd.read_csv(DATA / "csi500_membership.csv", encoding="utf-8-sig",
                    dtype=str)
    have = set(m["date"])
    months = pd.period_range("2026-01", "2026-10", freq="M") \
        .to_timestamp(how="end").normalize()
    import baostock as bs
    bs.login()
    rows = []
    try:
        for d in months:
            ds = d.strftime("%Y-%m-%d")
            if ds in have:
                continue
            rs = bs.query_zz500_stocks(date=ds)
            n = 0
            while rs.next():
                r = rs.get_row_data()          # updateDate, code, code_name
                rows.append([ds, r[1], r[2]])
                n += 1
            log(f"    membership {ds}: {n} 只")
            time.sleep(0.3)
    finally:
        bs.logout()
    if rows:
        add = pd.DataFrame(rows, columns=["date", "code", "name"])
        out = pd.concat([m, add], ignore_index=True)
        out = out.drop_duplicates(["date", "code"])
        out.to_csv(DATA / "csi500_membership.csv", index=False,
                   encoding="utf-8-sig")
    m2 = pd.read_csv(DATA / "csi500_membership.csv", encoding="utf-8-sig",
                     dtype=str)
    log(f"[membership] {m2['date'].nunique()} 期，止于 {m2['date'].max()}，"
        f"并集 {m2['code'].nunique()} 只")
    return sorted({r[3:] + "." + r[:2].upper() for r in m2["code"].unique()})


def extend_calendar() -> None:
    _backup("trade_calendar.csv")
    cal = pd.read_csv(DATA / "trade_calendar.csv", encoding="utf-8-sig")
    cal["date"] = pd.to_datetime(cal["date"])
    import baostock as bs
    bs.login()
    rs = bs.query_trade_dates(start_date="2026-01-01", end_date="2026-10-31")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    bs.logout()
    t = pd.DataFrame(rows, columns=["date", "is_trading"])
    t["date"] = pd.to_datetime(t["date"])
    t = t[t["is_trading"] == "1"]
    add = t[t["date"] > cal["date"].max()][["date"]]
    out = pd.concat([cal[["date"]], add]).drop_duplicates().sort_values("date")
    out.to_csv(DATA / "trade_calendar.csv", index=False, encoding="utf-8-sig")
    log(f"[calendar] +{len(add)} 个交易日，止于 {out['date'].max().date()}")


def extend_benchmark() -> None:
    _backup("benchmark.csv")
    b = pd.read_csv(DATA / "benchmark.csv", encoding="utf-8-sig")
    b["date"] = pd.to_datetime(b["date"])
    b = b.set_index("date")
    import baostock as bs
    bs.login()
    rs = bs.query_history_k_data_plus(
        "sh.000905", "date,open,high,low,close,volume,amount",
        start_date="2025-12-01", end_date="2026-10-31",
        frequency="d", adjustflag="3")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    bs.logout()
    n = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close",
                                    "volume", "amount"])
    n["date"] = pd.to_datetime(n["date"])
    n = n.set_index("date").rename(columns={"volume": "vol"})
    for c in ["open", "high", "low", "close", "vol", "amount"]:
        n[c] = pd.to_numeric(n[c], errors="coerce")
    common = b.index.intersection(n.index)
    diff = float((n.loc[common, "close"] / b.loc[common, "close"] - 1)
                 .abs().max()) if len(common) else float("nan")
    add = n[n.index > b.index.max()]
    out = pd.concat([b, add]).sort_index()
    out.reset_index().to_csv(DATA / "benchmark.csv", index=False,
                             encoding="utf-8-sig")
    log(f"[benchmark] 重叠 {len(common)} 日 closes 最大相对差 {diff:.2e}；"
        f"+{len(add)} 日，止于 {out.index.max().date()}")


def extend_tri() -> None:
    _backup("csi500_total_return.csv")
    t = pd.read_csv(DATA / "csi500_total_return.csv", encoding="utf-8-sig")
    t["date"] = pd.to_datetime(t["date"])
    t = t.set_index("date")
    import akshare as ak
    d = _retry(ak.stock_zh_index_hist_csindex, symbol="H00905",
               start_date="20251201", end_date=END)
    if d is None or d.empty:
        log("    [tri] 未取到数据")
        return
    d = d.rename(columns={"日期": "date", "收盘": "close"})[["date", "close"]]
    d["date"] = pd.to_datetime(d["date"])
    d["close"] = pd.to_numeric(d["close"], errors="coerce")
    d = d.dropna().set_index("date")
    common = t.index.intersection(d.index)
    diff = float((d.loc[common, "close"] / t.loc[common, "close"] - 1)
                 .abs().max()) if len(common) else float("nan")
    add = d[d.index > t.index.max()]
    out = pd.concat([t, add]).sort_index()
    out.reset_index().to_csv(DATA / "csi500_total_return.csv", index=False,
                             encoding="utf-8-sig")
    log(f"[tri] 重叠 {len(common)} 日 最大相对差 {diff:.2e}；"
        f"+{len(add)} 日，止于 {out.index.max().date()}")


def extend_csi300() -> None:
    _backup("csi300_daily.csv")
    c = pd.read_csv(DATA / "csi300_daily.csv", encoding="utf-8-sig")
    c["date"] = pd.to_datetime(c["date"])
    c = c.set_index("date")
    import baostock as bs
    bs.login()
    rs = bs.query_history_k_data_plus(
        "sh.000300", "date,open,high,low,close,preclose,volume,amount",
        start_date="2026-07-01", end_date="2026-10-31",
        frequency="d", adjustflag="3")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    bs.logout()
    n = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close",
                                    "preclose", "volume", "amount"])
    n["date"] = pd.to_datetime(n["date"])
    n["code"] = "sh.000300"
    n = n.set_index("date")
    for col in ["open", "high", "low", "close", "preclose"]:
        n[col] = pd.to_numeric(n[col], errors="coerce")
    common = c.index.intersection(n.index)
    diff = float((n.loc[common, "close"] / c.loc[common, "close"] - 1)
                 .abs().max()) if len(common) else float("nan")
    add = n[n.index > c.index.max()]
    out = pd.concat([c, add]).sort_index()
    out = out[["code", "open", "high", "low", "close", "preclose",
               "volume", "amount"]]
    out.reset_index().to_csv(DATA / "csi300_daily.csv", index=False,
                             encoding="utf-8-sig")
    log(f"[csi300] 重叠 {len(common)} 日 最大相对差 {diff:.2e}；"
        f"+{len(add)} 日，止于 {out.index.max().date()}")


def ensure_fin(codes: list[str]) -> None:
    """财报缓存补齐：新股补全历史；旧缓存只 append 新报告期，不改旧行。"""
    todo = []
    for c in codes:
        f = CACHE_FIN / f"{c}.csv"
        if not f.exists():
            todo.append(c)
            continue
        try:
            mx = pd.to_datetime(pd.read_csv(
                f, usecols=["statDate"], encoding="utf-8-sig")["statDate"]).max()
        except Exception:                         # noqa: BLE001
            mx = pd.NaT
        if pd.isna(mx) or mx < pd.Timestamp("2025-12-31"):
            todo.append(c)
    log(f"[fin] 需补 {len(todo)} 只")
    for i, c in enumerate(todo, 1):
        try:
            d = _retry(dl.fetch_fin, c)
        except Exception as e:                    # noqa: BLE001
            log(f"    ! {c} {type(e).__name__}: {e}")
            continue
        if d is None or d.empty:
            continue
        f = CACHE_FIN / f"{c}.csv"
        if f.exists():
            old = pd.read_csv(f, encoding="utf-8-sig")
            old_stat = pd.to_datetime(old["statDate"])
            d = d[pd.to_datetime(d["statDate"]) > old_stat.max()]
            d = pd.concat([old, d], ignore_index=True)
        d.to_csv(f, encoding="utf-8-sig")
        if i % 20 == 0:
            log(f"    fin {i}/{len(todo)}")


# --------------------------------------------------------------------------- #
# 3. 历史不变性指纹 + 重建面板
# --------------------------------------------------------------------------- #
PANEL_NAMES = (["close", "open", "high", "low", "adj_factor", "pb",
                "circ_mv", "vol", "amount", "turnover_rate", "float_share"]
               + ["roe", "yoyni", "yoyrev", "bvps", "gpm", "total_assets",
                  "asset_turnover", "accrual", "debt_ratio", "roe_std"])


def _hash(df: pd.DataFrame) -> str:
    return hashlib.md5(pd.util.hash_pandas_object(
        df, index=True).to_numpy().tobytes()).hexdigest()


def fingerprint() -> dict[str, dict]:
    """记录每个面板「≤2025-12-31 的行」的指纹**及其列集合**。

    单看哈希不够：2026 新上市的成分股会新增一列，整表哈希必然变化，但历史
    部分可能逐位没动。因此同时存列名，比对时按旧列重算。
    """
    fp = {}
    for name in PANEL_NAMES:
        f = DATA / f"{name}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, index_col=0, encoding="utf-8-sig")
        d.index = pd.to_datetime(d.index)
        d = d.loc[d.index <= CUT]
        fp[name] = {"hash": _hash(d), "cols": list(d.columns)}
    return fp


def guard(old_fp: dict[str, dict]) -> list[str]:
    """逐面板比对历史不变性；新增列不算改动（按旧列、旧行重算后必须一致）。"""
    new_fp = fingerprint()
    bad, note = [], []
    for name, old in old_fp.items():
        new = new_fp.get(name)
        if new is None:
            bad.append(f"{name}: 面板消失")
            continue
        if old["cols"] == new["cols"] and old["hash"] == new["hash"]:
            continue
        d = pd.read_csv(DATA / f"{name}.csv", index_col=0, encoding="utf-8-sig")
        d.index = pd.to_datetime(d.index)
        missing = [c for c in old["cols"] if c not in d.columns]
        if missing:
            bad.append(f"{name}: 丢失 {len(missing)} 列")
            continue
        if _hash(d.loc[d.index <= CUT, old["cols"]]) == old["hash"]:
            added = [c for c in new["cols"] if c not in old["cols"]]
            note.append(f"{name}: 旧行一致 ✓ 新增列 {added}")
        else:
            bad.append(f"{name}: 历史行被改动 ✗")
    for n in note:
        log(f"    {n}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()

    old_fp = fingerprint()
    log(f"旧面板指纹 {len(old_fp)} 个")

    if not a.check_only:
        codes = extend_membership()
        extend_calendar()
        extend_benchmark()
        extend_tri()
        extend_csi300()
        ensure_fin(codes)
        extend_all_daily(codes)

        log("\n[assemble] 重建面板 ...")
        dl.assemble()

    bad = guard(old_fp)
    log("\n[guard] 2025-12-31 之前旧行指纹对比："
        + ("全部一致 ✓" if not bad else f"{len(bad)} 个面板不一致 ✗ {bad}"))

    for name in ["close", "amount", "pb", "roe"]:
        d = pd.read_csv(DATA / f"{name}.csv", index_col=0, encoding="utf-8-sig")
        d.index = pd.to_datetime(d.index)
        log(f"    {name}: {d.shape}  {d.index.min().date()} ~ {d.index.max().date()}")


if __name__ == "__main__":
    main()

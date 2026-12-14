# -*- coding: utf-8 -*-
"""补齐 point-in-time 中证500 成分的历史并集数据。

两步：
  1. `--step membership` 按自然月月末查询 baostock `query_zz500_stocks(date=...)`
     （2019-12 ~ 2025-12 共 73 期），写出 `data/csi500_membership.csv`；
  2. `--step daily|fin|basic|assemble` 按该名单的并集（994 只）补齐缺口的日线与
     财报，随后直接调用原脚本的 assemble() 重建面板。

用法：python download_pit.py [--step membership|daily|fin|basic|assemble|all]

注意：membership 已存在时**不覆盖**（除非 `--force`）——全部回测结果都依赖这一份
名单，误重下会改变样本。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from download_csi500 import (CACHE_DAILY, CACHE_FIN, DATA, END,  # noqa: E402
                             START, fetch_daily, fetch_fin, to_bs, to_std)
import download_csi500 as dl  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# 历史成分名单（point-in-time）
# --------------------------------------------------------------------------- #
def step_membership(start: str = "2019-12-31", end: str = "2025-12-31",
                    force: bool = False) -> None:
    """按月查询真实成分名单 → csi500_membership.csv（date, code, name）。"""
    out = DATA / "csi500_membership.csv"
    if out.exists() and not force:
        log(f"  [membership] {out.name} 已存在，跳过（加 --force 可重下）")
        return
    import baostock as bs
    bs.login()
    months = pd.period_range(start[:7], end[:7], freq="M").to_timestamp(how="end").normalize()
    rows, fields = [], ["code", "code_name"]
    for d in months:
        ds = d.strftime("%Y-%m-%d")
        rs = bs.query_zz500_stocks(date=ds)
        fields = list(rs.fields)
        n = 0
        while rs.next():
            rows.append([ds] + rs.get_row_data())
            n += 1
        log(f"    {ds}: {n} 只")
        time.sleep(0.2)                    # 快速连查会被限流（见 CLAUDE.md 记录）
    bs.logout()
    m = pd.DataFrame(rows, columns=["date"] + fields)
    m.to_csv(out, index=False, encoding="utf-8-sig")
    log(f"  [membership] {out.name}：{m['date'].nunique()} 期 / "
        f"并集 {m['code'].nunique()} 只 → {len(m)} 行")


# --------------------------------------------------------------------------- #
# 已退市股票的日线回退源：Sina 对退市股票返回空 JSON（JSONDecodeError），
# baostock 仍有完整历史。字段语义对齐 fetch_daily 的输出（见 download_csi500）。
# --------------------------------------------------------------------------- #
_BS = {"on": False}


def _bs() -> object:
    import baostock as bs
    if not _BS["on"]:
        bs.login()
        _BS["on"] = True
    return bs


def fetch_daily_bs(code_std: str) -> pd.DataFrame:
    """baostock 日线 → 与 `fetch_daily` 相同列名的 DataFrame。"""
    bs = _bs()
    code = to_bs(code_std)
    s = f"{START[:4]}-{START[4:6]}-{START[6:]}"
    e = f"{END[:4]}-{END[4:6]}-{END[6:]}"
    cols = "date,open,high,low,close,volume,amount,turn"

    def q(flag: str) -> pd.DataFrame:
        rs = bs.query_history_k_data_plus(code, cols, start_date=s, end_date=e,
                                          frequency="d", adjustflag=flag)
        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
        return pd.DataFrame(rows, columns=rs.fields)

    raw, hfq = q("3"), q("1")          # 3=不复权  1=后复权
    if raw.empty:
        return pd.DataFrame()
    for c in ["open", "high", "low", "close", "volume", "amount", "turn"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.set_index("date")
    turn = raw["turn"].where(raw["turn"] > 0)          # % （与 Sina 的 turnover 同口径）
    raw["outstanding_share"] = raw["volume"] / (turn / 100.0)   # 流通股本（股）
    raw["turnover"] = turn / 100.0                     # 缓存文件里存小数
    if not hfq.empty:
        hfq = hfq.set_index("date")["close"].pipe(pd.to_numeric, errors="coerce")
        raw["close_hfq"] = hfq.reindex(raw.index)
    else:
        raw["close_hfq"] = float("nan")
    return raw[["open", "high", "low", "close", "volume", "amount",
                "outstanding_share", "turnover", "close_hfq"]]


def union_codes() -> list[str]:
    m = pd.read_csv(DATA / "csi500_membership.csv", encoding="utf-8-sig")
    return sorted({to_std(c) for c in m["code"].unique()})


def missing(codes: list[str], cache: Path, min_size: int,
            need_cols: list[str] | None = None) -> list[str]:
    """缺文件，或**缓存里的列不含新字段**（扩库后需重下）的股票。

    `need_cols` 只读表头判断，成本可忽略；没有它，扩 FIN_KEEP 后旧缓存会被
    当成「已下过」而永远不补新字段——静默缺数据比报错危险得多。
    """
    out = []
    for c in codes:
        f = cache / f"{c}.csv"
        if not f.exists() or f.stat().st_size < min_size:
            out.append(c)
            continue
        if need_cols:
            try:
                head = pd.read_csv(f, nrows=0, encoding="utf-8-sig").columns
            except Exception:                     # noqa: BLE001
                out.append(c)
                continue
            if not set(need_cols).issubset(set(head)):
                out.append(c)
    return out


def download(codes: list[str], cache: Path, fn, min_size: int, tag: str,
             force: bool = False, fallback=None, workers: int = 6,
             need_cols: list[str] | None = None) -> None:
    """并发拉取（Sina 单请求 10~20 s，串行太慢），失败项再**串行**走回退源。

    回退源 baostock 是全局单会话，不能并发，故放在第二轮单独处理。
    """
    cache.mkdir(parents=True, exist_ok=True)
    todo = missing(codes, cache, min_size, need_cols)
    log(f"[{tag}] 并集 {len(codes)} 只，缺 {len(todo)} 只（{workers} 线程）")
    t0, done, fail = time.time(), 0, 0
    lock = __import__("threading").Lock()

    def one(code: str) -> None:
        nonlocal done, fail
        f = cache / f"{code}.csv"
        d = pd.DataFrame()
        try:
            d = fn(code)
        except Exception as e:                    # noqa: BLE001
            if fallback is None:
                log(f"    ! {code} 失败 {type(e).__name__}: {e}")
        if not d.empty:
            d.to_csv(f, encoding="utf-8-sig")
        elif fallback is None:
            with lock:
                fail += 1
        with lock:
            done += 1
            if done % 50 == 0 or done == len(todo):
                el = time.time() - t0
                eta = el / max(done, 1) * (len(todo) - done) / 60
                log(f"    {tag} {done}/{len(todo)}  已用 {el/60:.1f} 分  "
                    f"剩余约 {eta:.0f} 分  失败 {fail}")

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))

    if fallback is not None:
        left = missing(codes, cache, min_size, need_cols)
        log(f"    {tag} 主源缺失 {len(left)} 只，串行走 baostock 回退")
        for code in left:
            f = cache / f"{code}.csv"
            try:
                d = fallback(code)
            except Exception as e:                # noqa: BLE001
                log(f"    ! {code} 回退失败 {type(e).__name__}: {e}")
                fail += 1
                continue
            if d.empty:
                log(f"    ! {code} 回退仍为空（多为退市且无历史）")
                fail += 1
                continue
            d.to_csv(f, encoding="utf-8-sig")
            log(f"    ~ {code} 回退成功（{len(d)} 行）")
            time.sleep(0.12)
    log(f"    [{tag}] 汇总：失败 {fail} 只 / 共 {len(todo)} 只")


def step_basic(codes: list[str]) -> None:
    """上市日期表扩展到历史并集（写 csi500_stock_basic_pit.csv）。"""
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
    bb = allb[allb.ts_code.isin(set(codes))].copy()
    out = DATA / "csi500_stock_basic_pit.csv"
    bb.to_csv(out, index=False, encoding="utf-8-sig")
    miss = sorted(set(codes) - set(bb.ts_code))
    log(f"  [basic] {out.name} 覆盖 {len(bb)}/{len(codes)} 只"
        + (f"，缺 {len(miss)} 只：{miss[:8]}" if miss else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all",
                    choices=["all", "membership", "daily", "fin", "basic",
                             "assemble"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.step in ("all", "membership"):
        step_membership(force=a.force)
    codes = union_codes()
    log(f"并集股票数: {len(codes)}")
    if a.step in ("all", "basic"):
        step_basic(codes)
    if a.step in ("all", "daily"):
        download(codes, CACHE_DAILY, fetch_daily, 200, "daily", a.force,
                 fallback=fetch_daily_bs)
    if a.step in ("all", "fin"):
        # 扩库后旧缓存缺新列，need_cols 让它们被识别为「待重下」
        download(codes, CACHE_FIN, fetch_fin, 50, "fin", a.force,
                 need_cols=["total_assets", "asset_turnover", "ocf_ni_ratio",
                            "debt_ratio"])
    if a.step in ("all", "assemble"):
        dl.assemble()


if __name__ == "__main__":
    main()

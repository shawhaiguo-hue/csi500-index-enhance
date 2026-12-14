# -*- coding: utf-8 -*-
"""2026 样本外诊断：同一套 alpha 分数下 A/B/C 三种构造的跟踪误差与超额。

**只做诊断，不改模型**：参数冻结在 2025-12-31 口径，仅把 `end` 延到 2026-10-31。
回答的问题是「2026 的 20% 跟踪误差是不是换个构造就能解决」——结论是不能，
三种构造在 2026 都突破 TE 约束（见 README「2026 真实样本外」一节）。

输出
----
output/oostest_2026_construct.csv   A/B/C × 毛净超额、IR、TE、累计、换手、β
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.stdout.reconfigure(encoding="utf-8")

from config import CFG, OUTPUT_DIR                            # noqa: E402
from factors import prepare                                   # noqa: E402
from backtest import (rank_composite, benchmark_returns,       # noqa: E402
                      performance_metrics, net_of_fees)
from construction import portfolio_backtest, stratified_sample  # noqa: E402
from optimizer import optimized_weights, portfolio_from_weights  # noqa: E402

LO, HI = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-31")


def metrics(w: pd.DataFrame, prep: dict, dates: pd.DatetimeIndex,
            bench: pd.Series, cfg) -> dict:
    res = portfolio_from_weights(w, prep, cfg)
    r = pd.Series(res["ret"], index=dates)
    t = pd.Series(res["turnover"], index=dates)
    m = (r.index >= LO) & (r.index <= HI)
    r_, b_, n_, t_ = r[m], bench.reindex(dates)[m], net_of_fees(r, cfg)[m], t[m]
    pair = pd.concat([r_.rename("p"), b_.rename("b")], axis=1).dropna()
    out = {}
    for tag, x in [("毛", r_), ("净", n_)]:
        mm = performance_metrics(x, b_)
        out[f"{tag}超额"] = mm["年化超额"]
        out[f"{tag}IR"] = mm["信息比率"]
    out["TE"] = performance_metrics(r_, b_)["跟踪误差"]
    out["累计"] = float((1 + r_).prod() - 1)
    out["基准累计"] = float((1 + b_).prod() - 1)
    out["月换手"] = float(t_.mean())
    out["β"] = float(pair["p"].cov(pair["b"]) / pair["b"].var())
    return out


def main() -> None:
    cfg = replace(CFG, end="2026-10-31")
    frozen = ["alpha_items", "alpha_signs", "alpha_weights", "top_n",
              "comsn", "min_adv", "use_pit_membership", "opt_lambda_te"]
    for k in frozen:
        assert getattr(cfg, k) == getattr(CFG, k), f"参数未冻结: {k}"

    prep = prepare(cfg)
    dates, ret_all = prep["dates"], prep["returns"]
    if dates[-1] < LO:
        raise SystemExit("数据未扩展到 2026-10，先跑 extend_2026.py")
    bench = benchmark_returns(dates, cfg)["bench"]
    score = rank_composite(prep["factors"], cfg.alpha_items,
                           cfg.alpha_signs, cfg.alpha_weights)

    res_a = portfolio_backtest(score, ret_all, dates, "A", cfg,
                               top_n=cfg.top_n, buy_rank=cfg.buffer_buy,
                               sell_rank=cfg.buffer_sell)
    rows = [
        {"构造": f"A 等权top{cfg.top_n}",
         **metrics(res_a["weights"], prep, dates, bench, cfg)},
        {"构造": "B 行业分层(产品)",
         **metrics(stratified_sample(score, cfg.top_n, prep, cfg),
                   prep, dates, bench, cfg)},
        {"构造": f"C 跟踪优化λ={cfg.opt_lambda_te:g}",
         **metrics(optimized_weights(score, prep, cfg.opt_lambda_te, cfg),
                   prep, dates, bench, cfg)},
    ]
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "oostest_2026_construct.csv", index=False,
               encoding="utf-8-sig")
    print("== 2026 OOS（10 个月，参数冻结）三种构造")
    print(tbl.round(4).to_string(index=False))
    print(f"\n结果已写入 {OUTPUT_DIR}/oostest_2026_construct.csv")


if __name__ == "__main__":
    main()

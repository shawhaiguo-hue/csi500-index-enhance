# -*- coding: utf-8 -*-
"""point-in-time 成分修正的干净消融（披露用，不参与任何选择）。

三种口径、同一套因子/构造（BP+LowVol，行业分层抽样）：
  A. 时点真实成分（现用，PIT）
  B. 当前 500 只回填全历史（旧做法，幸存者偏差）
  C. 全历史并集 994 只、不加成分约束（对照：证明 B 的偏差方向）

只写出 output/pit_ablation.csv，不覆盖任何既有结果文件。
"""
from __future__ import annotations

import sys
from dataclasses import replace

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

import config  # noqa: E402
from config import CFG, OUTPUT_DIR  # noqa: E402
from factors import prepare, neutralize_pipeline  # noqa: E402
from optimizer import canonical_portfolio  # noqa: E402


def metrics_row(prep: dict, label: str) -> dict:
    canon = canonical_portfolio(prep, CFG)
    m = canon["metrics"]
    ret, bench = canon["ret"], None
    from backtest import benchmark_returns
    bench = benchmark_returns(prep["dates"], CFG)["bench"].reindex(ret.index).dropna()
    tr = ret.index < pd.Timestamp("2023-01-01")
    from backtest import performance_metrics
    m_tr = performance_metrics(ret[tr], bench[bench.index < pd.Timestamp("2023-01-01")])
    m_te = performance_metrics(ret[~tr], bench[bench.index >= pd.Timestamp("2023-01-01")])
    return {
        "口径": label,
        "年化超额": m["年化超额"],
        "信息比率": m["信息比率"],
        "跟踪误差": m["跟踪误差"],
        "超额最大回撤": m["超额最大回撤"],
        "月度胜率": m["月度胜率"],
        "年化收益": m["年化收益"],
        "月均换手": float(canon["turnover"].iloc[1:].mean()),
        "训练_超额": m_tr["年化超额"],
        "训练_信息比率": m_tr["信息比率"],
        "测试_超额": m_te["年化超额"],
        "测试_信息比率": m_te["信息比率"],
    }


def main() -> None:
    rows = []

    # A：现用口径（PIT）
    prep_pit = prepare(CFG)
    rows.append(metrics_row(prep_pit, "时点真实成分（PIT，现用）"))
    print("A done", rows[-1], flush=True)

    # 无 PIT 的底料：股票池放宽到全并集 994 只
    prep_all = prepare(replace(CFG, use_pit_membership=False))

    # C：全并集、不加成分约束
    rows.append(metrics_row(prep_all, "全历史并集 994 只（无成分约束）"))
    print("C done", rows[-1], flush=True)

    # B：当前 500 只回填全历史（旧做法）
    cur = set(prep_all["universe"].index)
    cols = prep_all["valid"].columns
    valid_old = prep_all["valid"].copy()
    valid_old.loc[:, ~cols.isin(list(cur))] = False
    raw_m_old = {k: v.where(valid_old).replace([float("inf"), -float("inf")], float("nan"))
                 for k, v in prep_all["raw_monthly"].items()}
    factors_old = neutralize_pipeline(raw_m_old, CFG.industries)
    prep_old = dict(prep_all)
    prep_old.update(valid=valid_old, raw_monthly=raw_m_old, factors=factors_old)
    rows.append(metrics_row(prep_old, "当前 500 只回填全历史（旧做法）"))
    print("B done", rows[-1], flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "pit_ablation.csv", index=False, encoding="utf-8-sig")
    print("\n" + out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

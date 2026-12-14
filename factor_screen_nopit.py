# -*- coding: utf-8 -*-
"""对照口径的因子检验：用「当前 500 只回填全历史」的股票池重跑三道门。

**用途只有一个**：量化幸存者偏差对因子结论的影响（README「因子」章的 Growth 脚注）。
主流程（`run_all.py`）用的是 point-in-time 成分，这里刻意把股票池换回旧做法，
其余（因子、中性化、三道门规则）完全相同，所以两组 `factor_screen*.csv` 可以直接对照。

只写出 `output/factor_screen_noPIT.csv`，不覆盖任何其它结果文件。
约 3~5 分钟，不在 `run_all.py` 里。

用法：python factor_screen_nopit.py
"""
from __future__ import annotations

import sys
from dataclasses import replace

sys.stdout.reconfigure(encoding="utf-8")

from config import CFG  # noqa: E402
from factors import prepare, neutralize_pipeline  # noqa: E402
from factor_analysis import three_gate_screen  # noqa: E402


def main() -> None:
    prep_all = prepare(replace(CFG, use_pit_membership=False))
    cur = set(prep_all["universe"].index)          # 当前 500 只
    cols = prep_all["valid"].columns
    valid_old = prep_all["valid"].copy()
    valid_old.loc[:, ~cols.isin(list(cur))] = False   # 只留当前名单 → 制造旧口径
    raw = {k: v.where(valid_old).replace([float("inf"), float("-inf")], float("nan"))
           for k, v in prep_all["raw_monthly"].items()}
    prep_old = dict(prep_all)
    prep_old.update(valid=valid_old, raw_monthly=raw,
                    factors=neutralize_pipeline(raw, CFG.industries))
    tbl = three_gate_screen(prep_old, out_name="factor_screen_noPIT.csv",
                            label="旧口径（当前500回填）")
    cols_show = [c for c in ["因子", "Rank IC", "IC t值", "最大相关", "边际t值", "结论"]
                 if c in tbl.columns]
    print(tbl[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()

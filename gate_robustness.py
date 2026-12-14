# -*- coding: utf-8 -*-
"""两道门的稳健性诊断：口径效应、控制效应、以及门 2 的顺序敏感性。

回答两个在「因子筛选」一节里必须写清、但主流程不输出的问题：

1. **门 3 未通过，是「冗余」还是「证明不了」？** 把同一个因子的 t 值放在四种口径下
   （秩/水平 × 有无控制）对照，并拆出控制的下降里有多少来自系数均值、有多少来自
   系数序列的方差。若下降主要来自方差，门 3 的严格性就是统计效力的代价。
2. **门 2 的顺序会不会改变最终因子集？** 门 2 与「已进入候选」比较，按 |ICIR| 降序
   逐个判断；把顺序反转，重跑一次候选池与决定层，看最终集合是否变化。

只写 output/gate_robustness.csv 与 output/gate2_order.csv，不改任何结论、不动 config。

用法：python gate_robustness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from config import CFG, OUTPUT_DIR                        # noqa: E402

CANDIDATES = ["BP", "ROE", "Growth", "Reversal", "Liquidity", "LowVol",
              "Accrual", "AssetTurn", "GrossProf", "ROEStab"]


def _fm_coefs(prep: dict, name: str, controls, rank: bool) -> np.ndarray:
    """逐月横截面回归，返回该因子的系数序列（rank=True 时先做截面百分位）。"""
    f, ret, dates = prep["factors"], prep["returns"], prep["dates"]
    cols = list(controls) + [name]
    coefs = []
    for i in range(len(dates) - 1):
        X = pd.concat({k: f[k].iloc[i] for k in cols}, axis=1)
        df = pd.concat([X, ret.iloc[i + 1].rename("y")], axis=1).dropna()
        if len(df) < 30:
            continue
        if rank:
            df = df.rank(pct=True)
        A = np.column_stack([np.ones(len(df)), df[cols].values])
        beta, *_ = np.linalg.lstsq(A, df["y"].values, rcond=None)
        coefs.append(beta[-1])
    return np.array(coefs)


def _t(c: np.ndarray) -> float:
    return c.mean() / (c.std(ddof=1) / np.sqrt(len(c))) if len(c) > 2 else np.nan


def run_gate_robustness(prep: dict, cfg=CFG) -> pd.DataFrame:
    rows = []
    for name in CANDIDATES:
        others = [k for k in CANDIDATES if k != name] + ["MV"]
        lv0, lv1 = _fm_coefs(prep, name, [], False), _fm_coefs(prep, name, others, False)
        rk0, rk1 = _fm_coefs(prep, name, [], True), _fm_coefs(prep, name, others, True)
        row = {"因子": name,
               "t水平无控制": _t(lv0), "t水平全控制": _t(lv1),
               "t秩无控制": _t(rk0), "t秩全控制": _t(rk1),
               "均值比(秩,控制/不控制)": rk1.mean() / rk0.mean(),
               "标准差比(秩,控制/不控制)": rk1.std(ddof=1) / rk0.std(ddof=1)}
        d = rk0 - rk1
        row["系数均值差"] = rk0.mean() - rk1.mean()
        row["系数均值差SE"] = d.std(ddof=1) / np.sqrt(len(d))
        rows.append(row)
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "gate_robustness.csv", index=False, encoding="utf-8-sig")
    print("\n门的口径效应（秩 vs 水平）与控制效应：")
    print(tbl.round(4).to_string(index=False))
    return tbl


def run_gate2_order(prep: dict, cfg=CFG) -> pd.DataFrame:
    """门 2 顺序反转后的候选池与决定层输出。"""
    from factor_analysis import factor_decision, three_gate_screen

    base = pd.read_csv(OUTPUT_DIR / "factor_screen.csv")
    pool_now = base.loc[base["结论"] == "候选", "因子"].tolist()

    # 反转顺序：按 |ICIR| 升序逐个判断门 2（门 1/门 3 与顺序无关，直接沿用）
    stat = base.set_index("因子")
    kept = []
    for k in sorted(CANDIDATES, key=lambda x: abs(stat.loc[x, "ICIR"])):
        # 门 2：与**已进入**候选比较，顺序反转后重新累加
        redundant = any(
            abs(prep["factors"][k].corrwith(prep["factors"][j], axis=1).mean())
            >= 0.5 for j in kept)
        useful = (stat.loc[k, "门1 IC|t|≥2"] == "✓"
                  or stat.loc[k, "门3 |t|≥2且FDR q≤0.10"] == "✓")
        if useful and not redundant:
            kept.append(k)
    pool_rev = kept

    rows = []
    for label, pool in (("注册顺序（|ICIR| 降序）", pool_now),
                        ("反转顺序（|ICIR| 升序）", pool_rev)):
        dec = factor_decision(prep, pool, cfg)
        rows.append({"顺序": label, "候选池": "+".join(pool),
                     "兜底": dec.get("fallback", ""),
                     "必需因子": "+".join(dec["required"]),
                     "最终因子集": "+".join(dec["selected"])})
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUTPUT_DIR / "gate2_order.csv", index=False, encoding="utf-8-sig")
    print("\n门 2 的顺序敏感性：")
    print(tbl.to_string(index=False))
    return tbl


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from factors import prepare
    _prep = prepare()
    run_gate_robustness(_prep)
    run_gate2_order(_prep)

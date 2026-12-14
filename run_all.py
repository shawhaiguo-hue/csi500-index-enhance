# -*- coding: utf-8 -*-
"""一键复现：因子检验 → 回测 → 收益归因 → 产品要素。

用法（项目根目录或本目录均可）：
    conda activate quant
    python run_all.py

所有图表/表格写入 output/。
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # 无界面后端，脚本可无人值守运行

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from config import CFG, OUTPUT_DIR                               # noqa: E402
from factors import (prepare, run_single_factor_tests,        # noqa: E402
                     pit_audit)
from backtest import run_backtest                                # noqa: E402
from attribution import run_attribution                          # noqa: E402
from product import run_product                                  # noqa: E402
from factor_analysis import (run_factor_analysis,                 # noqa: E402
                             candidate_pool, subset_search,
                             factor_decision, annotate_selected)
from construction import run_constructions                       # noqa: E402
from walkforward import run_walkforward                          # noqa: E402
from states import run_states                                    # noqa: E402
from optimizer import (canonical_portfolio, lambda_sweep,        # noqa: E402
                       pick_lambda)

FACTOR_NAMES = ["BP", "ROE", "Growth", "Reversal", "Liquidity", "LowVol",
                "MV", "Momentum", "Accrual", "AssetTurn", "GrossProf",
                "ROEStab", "DebtRatio"]


def main() -> None:
    """按依赖顺序跑完整流水线，把全部表格与图表写入 output/。

    顺序有依赖：因子检验产出的门与因子集是后面回测、构造、归因的输入，
    所以不能拆开乱序执行；只想复现其中一项，见 运行说明.md 的脚本表。
    """
    print("=" * 64)
    print("期末项目：公募中证500 指数增强多因子策略 —— 一键复现")
    print("=" * 64)

    print("\n[1/6] 载入数据并构建因子 ...")
    prep = prepare()
    print(f"      月末样本 {len(prep['dates'])} 期，"
          f"{prep['dates'][0].date()} ~ {prep['dates'][-1].date()}")

    print("\n[1b/6] point-in-time 成分审计（幸存者偏差修正的量化）...")
    audit = pit_audit(prep)
    if audit is None:
        print("       ⚠ 未找到 csi500_membership.csv，股票池退化为"
              "「当前 500 只回填全历史」，存在幸存者偏差")
    else:
        audit.to_csv(OUTPUT_DIR / "pit_universe.csv", index=False,
                     encoding="utf-8-sig")
        print(f"       每期真实成分 {audit['真实成分数'].min()}~"
              f"{audit['真实成分数'].max()} 只；"
              f"过流动性门槛中位 {audit['过流动性门槛'].median():.0f} 只")
        print(f"       旧做法（当前 500 只回填）：平均多收 "
              f"{audit['旧做法多收(幸存者)'].mean():.0f} 只、漏掉 "
              f"{audit['旧做法漏掉(被调出)'].mean():.0f} 只")

    print("\n[2/6] 单因子检验（IC / 分组 / 多空）...")
    run_single_factor_tests(prep, names=FACTOR_NAMES)

    print("\n[2b/6] 候选因子（三道门，召回层）...")
    pool = candidate_pool(prep, CFG)
    print(f"       候选池：{' / '.join(pool['pool'])}")

    print("\n[2c/6] 决定层：产品口径定因子集（不看组合期绩效）...")
    sel = subset_search(prep, pool["pool"], CFG)      # 枚举 + 容量损耗（披露）
    dec = factor_decision(prep, pool["pool"], CFG, capacity=sel["capacity"])
    annotate_selected(sel["table"], dec["selected"])  # 披露表打「选中」标记
    if dec["fallback"]:
        print(f"       必需因子：无（候选池内无人达到 |边际 t| ≥ 2）→ "
              f"兜底取边际最强的 {dec['required'][0]}")
    else:
        print(f"       必需因子：{'、'.join(dec['required'])}"
              f"（控制其余候选后 |边际 t| ≥ 2）")
    print(f"       第二因子：{dec['second']}（配对容量损耗最小 + 跨簇）")
    print(f"       最终因子集：{' + '.join(dec['selected'])}")
    print(f"       [披露] 被否决的「训练期 IR argmax」规则会选出 "
          f"{' + '.join(sel['old_selected'])}"
          f"（后向 {' → '.join(sel['old_path'])}）")
    if sorted(dec["selected"]) != sorted(CFG.alpha_items):
        # 与 λ 规则同样的纪律：规则先定后测，config 必须与规则结论一致。
        # 不一致说明代码/参数变了，应改 config 后重跑，而不是沿用旧因子集。
        print(f"       ⚠ 决定层与 config 不一致：请把 alpha_items 改为 "
              f"{dec['selected']} 后重跑")
        raise SystemExit(1)

    print("\n[3/6] 研究模型的跟踪优化 λ 前沿（选 λ 的预先规则）...")
    from backtest import rank_composite
    score = rank_composite(prep["factors"], CFG.alpha_items,
                           CFG.alpha_signs, CFG.alpha_weights)
    sweep = lambda_sweep(score, prep, CFG, out_dir=OUTPUT_DIR)
    # 选 λ 的规则是先定的：训练期 TE∈[3%,8%]、且 λ>0（偏离惩罚项必须存在，
    # 否则构造退化回纯 alpha 最大化）者中训练期 IR 最大。
    chosen = pick_lambda(sweep, period="train", min_lambda=1e-9)
    print(f"       预设规则选出 λ = {chosen:g}（config 当前 "
          f"opt_lambda_te = {CFG.opt_lambda_te:g}）")
    if abs(chosen - CFG.opt_lambda_te) > 1e-9:
        # 选参规则是**先定后测**的，config 必须与规则结论一致；不一致
        # 说明代码/参数变了，应改 config 后重跑，而不是沿用旧 λ。
        print(f"       ⚠ 规则与 config 不一致：请把 opt_lambda_te 改为 "
              f"{chosen:g} 后重跑")

    print("\n[3b/6] 规范优化组合（单一事实来源）...")
    canon = canonical_portfolio(prep, CFG)
    m = canon["metrics"]
    dg = canon.get("diagnostics")
    print(f"       构造：{canon['name']} | "
          f"超额 {m['年化超额']:+.2%} | TE {m['跟踪误差']:.2%} | "
          f"IR {m['信息比率']:.2f} | 超额MDD {m['超额最大回撤']:.2%} | "
          f"有效持股 {canon['effective_n'].mean():.0f} | "
          f"月均换手 {canon['turnover'].iloc[1:].mean():.1%}")
    if dg:
        print(f"       （研究模型诊断）换手顶格 {dg['turnover_binding'].mean():.0%} | "
              f"λ = {canon['lambda']:g}")

    print("\n[3c/6] 回测：规范优化组合（主模型）+ 等权三档消融 ...")
    bt = run_backtest(prep, CFG, canon=canon)
    bt["canonical"] = canon

    print("\n[4/6] 因子独立性 / 显著性 / 稳健性 / 中性证据 / 样本外 ...")
    run_factor_analysis(prep, bt,
                        pre_sel={"pool_tbl": pool, "sel": sel, "dec": dec})

    print("\n[5/6] 构造层：三级消融 / 持股数 / 缓冲带 / 暴露 / 流动性—容量...")
    run_constructions(prep, bt)

    print("\n[5b/6] 前向选择（walk-forward）+ 块自举 ...")
    run_walkforward(prep, CFG)

    print("\n[6/6] 收益归因、风险分析与产品要素 ...")
    run_attribution(prep, bt)
    run_product(prep, bt)

    print("\n[6b/6] 状态归因（牛熊 / 大小盘 / 基准急涨急跌）...")
    run_states(prep, bt)

    print("\n" + "=" * 64)
    print(f"完成。结果文件已写入：{OUTPUT_DIR}")
    print("=" * 64)


if __name__ == "__main__":
    main()

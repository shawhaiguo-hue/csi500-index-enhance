# -*- coding: utf-8 -*-
"""申万行业归属：用当前分类快照，不做 in_date 时点过滤。

为什么不用 `utils._industry_on_date` 的原生 PIT 语义
---------------------------------------------------
`stk_company_info.csv` 的 `in_date` 记录的是该股**当前这条分类**的建档日，
不是它历史上属于该行业的第一天。申万 2021 年做过一次批量调整（1357 只），
这批股票在 2019–2021 的 `in_date` 都在 2021 年之后，于是按 PIT 过滤时
「整段没有行业」——行业中性化把因子置为 NaN，组合只能买到指数的 2/3，
这不是市场约束，是数据打标造成的假缺口。

行业是慢变量（申万一级一年调整有限），用当前快照回填全部历史是业界回测的
标准近似。代价是存在轻微前视：2020 年被重分类的股票，用的是它后来的行业。
该局限如实写入报告披露章节。
"""
from __future__ import annotations

import pandas as pd

from utils.utils import _get_industries

_SNAPSHOT: dict[str, pd.DataFrame] = {}


def industry_snapshot(ind: str = "l1_code") -> pd.DataFrame:
    """每股一行（最新一条分类），in_date 置为占位、out_date 清空。

    这样 `utils._industry_on_date` 对任何日期都会返回同一张全量快照，
    不必改动共享的 utils 模块。
    """
    if ind in _SNAPSHOT:
        return _SNAPSHOT[ind]
    t = _get_industries(ind).dropna(subset=[ind]).sort_values("in_date")
    t = t[~t.index.duplicated(keep="last")].copy()
    t["in_date"] = pd.Timestamp("1900-01-01")
    t["out_date"] = pd.NaT
    _SNAPSHOT[ind] = t
    return t

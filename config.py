# -*- coding: utf-8 -*-
"""期末项目全局配置：所有可调参数集中于此，保证结果可复现。

产品形态 = **公募中证500 指数增强**：
    基准 / 股票池 = 中证500（000905）
    行业中性化 + 市值中性化（公募指增的风控核心）
    高仓位、不做空、不用股指期货对冲
    费率按公募口径：管理费 + 托管费，**不设业绩提成**

用法：其它模块 `from .config import CFG` 或直接 `import config`。
所有路径均基于本文件位置向上定位到含 `data/` 的项目根目录，因此在任何
工作目录下都能运行。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


def find_root() -> Path:
    """向上定位到含 data/ 目录的项目根。"""
    here = Path(__file__).resolve().parent
    for p in [here, *here.parents]:
        if (p / "data").exists():
            return p
    raise FileNotFoundError("找不到包含 data/ 的项目根目录")


ROOT = find_root()
DATA_DIR = ROOT / "data"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class Config:
    # ---- 样本区间 ----
    load_start: str = "2019-01-01"      # 数据加载起点（留出因子回看窗口）
    bt_start: str = "2019-12-01"        # 回测/检验首个调仓月末
    end: str = "2025-12-31"             # 数据截止

    # ---- 股票池过滤 ----
    min_listed_days: int = 120          # 上市满 120 天才纳入
    # 单日成交额最低门槛（千元），剔除停牌/极冷门
    min_amount: float = 50_000.0
    # 20 日均成交额门槛（千元）。**这是容量的第一性约束**：
    # 等权 250 只时，单票不超日均成交额 10% 对应的管理规模上限
    # ≈ 持股数 × 门槛 × 10%；门槛 1 亿元 ⇒ 容量约 25 亿元。
    # 门槛越高，可装的钱越多，但选股域越窄、超额越薄——取舍见
    # construction_liquidity.csv（流动性门槛敏感性表）。
    min_adv: float = 100_000.0

    # point-in-time 成分约束。**默认开启**：股票池只取「当期确实是中证500 成分」的
    # 股票，避免拿当前名单回填全历史造成的幸存者偏差。
    # 置 False 仅用于 `pit_ablation.py` 量化这一偏差的大小（披露用，非选择依据）。
    use_pit_membership: bool = True

    # ---- 因子参数（全部中低频，避开高频量价）----
    price_window: int = 60              # 反转 / 低换手 / 低波动的回看窗口
    momentum_window: int = 120          # 动量对照因子的回看窗口
    industries: str = "l1_code"         # 行业中性化口径：申万一级

    # ---- 组合 / 回测参数 ----
    top_n: int = 250                    # 每期选股数（容量与跟踪误差的平衡点）
    rebalance: str = "M"                # 月末调仓
    # 往返交易成本。calc_nav 的换手口径是 0.5·Σ|Δw|（单边换手），
    # 完整换仓 turnover=1、成本=comsn，对应「卖出+买入」两侧，
    # 故此处填往返费率 0.30%（= 单边 0.15% × 2）。
    comsn: float = 0.0030

    # ---- 主模型的构造方式 ----
    # "stratified" = 行业分层等比例抽样（行业名额对齐基准行业权重，行业内按
    #               alpha 分数取前 n_s 只等权）；"optimized" = 跟踪优化器（QP）。
    # 选法与 λ 用**同一把预先写定的尺子**：训练期（2020–2022）TE ∈ [3%, 8%]
    # 者中训练期 IR 最大。规则只看训练期，全样本结果是选完之后才看的：
    #     A 等权 top-250     训练 TE 3.98%  IR 1.48
    #     B 行业分层抽样     训练 TE 3.47%  IR 1.56   ← 选中
    #     C 跟踪优化 λ=3     训练 TE 8.01%  IR 0.54   （TE 越界，被规则排除）
    #     C 跟踪优化 λ=30    训练 TE 7.02%  IR 0.52
    #     C 跟踪优化 λ=100   训练 TE 4.90%  IR 0.72   （λ 规则在同一族内选出）
    # 全样本（选完后才看，见 construction_ablation.csv / construction_train_test.csv）：
    #     B 超额 3.46% / IR 0.98 / TE 3.54% / 超额MDD −5.39% / 容量 25.2 亿
    #     C 超额 2.87% / IR 0.56 / TE 5.12% / 超额MDD −10.42% / 容量 11.4 亿
    # 测试期（2023–2025）两者 IR 打平（0.42 vs 0.41）、C 超额略高（2.23% vs
    # 1.51%），但 C 的 TE 高 1.8pp、容量只有一半。即：B 用更小的跟踪风险拿到
    # 同样的样本外超额——这是 TE/容量口径下的占优，不是挑数。
    # C 保留为**研究模型**：λ 前沿、容量—超额前沿、换手敏感性都在它身上做，
    # 用来解释「为什么带跟踪约束的 QP 会输给朴素分层」。
    canonical_construction: str = "stratified"
    # 研究模型的 alpha 因子。因子集由**两层筛选**决定（run_all [2c]）：
    #   召回层 = 三道门在全样本上的「候选」结论（BP / Growth / Liquidity），
    #   宁可多放一个让决定层去否决；LowVol 因与 Liquidity 相关 0.63 被门 2 剔除。
    #   决定层 = 产品口径，只读全样本因子信息与结构性约束：
    #     (1) 必需因子：控制其余候选 + MV 后 |边际 t| ≥ 2 → 只有 Growth
    #         （控制 BP/Liquidity 后 t=2.79，是唯一有独立信息的因子）；
    #     (2) 第二因子：与必需因子配对后容量损耗最小、且跨簇 → BP。
    #         BP+Growth 损耗 0.27pp，Growth+Liquidity 反而 0.64pp（Growth
    #         的 alpha 在小盘成长股，BP 是它的容量互补）；BP 与 Growth 相关
    #         -0.22（跨簇），Liquidity 与 BP 同簇（+0.27）。
    #   排除 Liquidity：单因子强度与边际 t 都强于 BP（4.97/1.46 vs 2.15/0.45），
    #   但对 BP+Growth 无增量（t=1.44）且与之同簇。**这一步是产品判断
    #   （跨簇分散 + 容量），不是统计结论**——统计上区分不了 BP 与 Liquidity。
    #   为什么不用「训练期组合 IR 的 argmax」：训练期只有 36 个月，候选池全部
    #   非空子集两两配对 |t| ≤ 1.67 全部不显著，argmax 落在噪声上，必然收敛
    #   到单因子（本数据下是 Liquidity，测试期 IR 仅 0.27）。子集绩效表
    #   factor_subset_search.csv 只作披露，不参与选择。
    # 因子集由 factor_analysis.factor_decision 的**先定后测**规则给出，
    # 本字段只做校验（不一致时 run_all 会报错）。2026-11 补入 point-in-time
    # 成分后重新执行该规则，结论从 {BP, Growth} 变为 {BP, LowVol}：
    # 幸存者偏差修正后 Growth 的 IC t 只剩 0.41（原 2.79 的边际 t 是偏差产物）。
    alpha_items: list = field(default_factory=lambda: ["BP", "LowVol"])
    alpha_signs: list = field(default_factory=lambda: [1, 1])
    # 因子合成权重：**等权**（rank 标准化后取均值）。不做数据驱动优化——
    # 36 个月不足以可靠估计两个因子的合成权重，多估一个参数只会放大
    # 样本内过拟合；等权也是多因子指增的标准做法。
    alpha_weights: list = field(default_factory=lambda: [0.5, 0.5])
    # 换手缓冲带（持股数 n 的倍数）：n=250 → 买入前 200 / 卖出跌出 325
    use_buffer: bool = True
    buffer_buy: int = 200               # 新纳入：进入前 200 名强制纳入（=0.8×n）
    buffer_sell: int = 325              # 剔除：持仓跌出前 325 名才卖出（=1.3×n）

    # ---- 跟踪优化器（公募指增的权重构造）----
    # 逐期解一个凸二次规划（行业预算锁定 → 按行业精确解耦，解析 KKT + 二分）：
    #   min  −aᵀw + λ‖w−w_b‖² + κ‖w−上期持仓‖²
    #   s.t. Σ_{i∈s}w_i = wb_s（行业主动偏离≡0）, 0≤w_i≤min(2%, 10%·ADV_i/AUM),
    #        单边换手≤opt_turnover_cap
    # w_b = 流通市值归一化的指数权重代理（无真实中证500 权重，如实披露）。
    # λ 由「训练期 2020–2022 IR 最大且 TE∈[3%,8%]、λ>0」的**预先写定**规则选出。
    # 规则要求 λ>0——λ=0 时目标里没有「相对指数权重偏离」的惩罚项，构造就
    # 退化成纯 alpha 最大化，不再是跟踪优化器。
    # 规则在补入 point-in-time 成分、因子集随之由 BP+Growth 变为 BP+LowVol 后
    # 重新执行，结论为 λ=100（全样本超额 2.87%、TE 5.12%、IR 0.56）。
    # 全样本前沿（BP+LowVol）：λ=3 → 3.71%/7.21%/0.51；λ=30 → 3.32%/6.63%/0.50；
    # λ=300 → 2.28%/3.36%/0.68（训练 TE 已跌破 3% 下界，被规则排除）。
    # 见 optimizer_lambda_sweep.csv。
    opt_lambda_te: float = 100.0
    # 行业预算在本实现中锁定基准 → 主动偏离恒为 0，严于该 ±2% 上限。
    opt_eps_ind: float = 0.02
    opt_w_ub: float = 0.02              # 单票权重上限 2%
    # 流动性上限：w_i ≤ max_participation · ADV_i / AUM_target。
    # 只看 alpha 的优化器会满仓压在「高分但成交额刚过 1 亿」的小票上，
    # 结果是组合容量被单票锁死在 5 亿。按目标规模反推逐股上限，既保留
    # alpha 又不让任何一笔交易超过日均成交额的 10%。AUM_target=0 关闭该约束。
    # 目标规模由容量—超额前沿定（见 product_capacity_frontier.csv：把 AUM 当作
    # 约束参数重解优化器，看为了装下这些钱要放弃多少超额；2F 主模型）：
    #   目标  5 亿 → 超额 6.18%（损耗 0.01pp），被上限约束的权重占比 0.2%
    #   目标 10 亿 → 超额 5.90%（损耗 0.27pp），占比 14.3%
    #   目标 20 亿 → 超额 5.52%（损耗 0.65pp），占比 32.2%
    #   目标 30 亿 → 超额 4.48%（损耗 1.69pp），占比 41.3%
    # 20 亿是「超额损耗仍 <1pp」的最大档；10 亿取作**保守设计点**——产品按
    # 10 亿构造，规模成长到 20 亿以内损耗仍不到 0.7pp，不必重解就能容纳。
    # 冲击成本另计——η 无法由这批数据估计，见 product_capacity_impact.csv
    # （10 亿、η=1 时再损失约 1.79pp，η=0.5 约 0.89pp）。
    opt_aum_target: float = 1.0e9       # 目标规模 10 亿（保守设计点）
    opt_adv_window: int = 20            # 日均成交额回看窗口（交易日）
    # 单边换手上限 20%/期（≈ 4.8 倍/年）。超限时在目标函数里加
    # κ‖w−上期持仓‖² 并二分 κ——**不能把权重往基准拉**，那会把 alpha 一起抹掉
    # （实测：拉向基准的旧做法在 30% 上限下超额归零）。
    # 换手口径 = 0.5·Σ|w − 上期漂移持仓|，含**被迫卖出**：上期持仓中本期已
    # 无法交易（停牌/无成交额）的部分无条件计入预算。买入门槛不做卖出触发——
    # 持仓跌破流动性门槛后允许保留（只受逐股上限约束），否则 16% 的换手预算
    # 会花在抛售刚跌破门槛的持仓上。实测该口径下 73 期全部落在 20% 以内。
    opt_turnover_cap: float = 0.20
    opt_min_names: int = 20             # 合格池过小则当期不建仓

    # ---- 产品要素（用于 product.py 测算）----
    # 公募指增费率：管理费 0.8%~1.2%、托管费 0.15%~0.20%，
    # **不设业绩提成**（业绩提成是私募/专户的做法）。
    mgmt_fee: float = 0.010             # 管理费 1.0%/年
    custody_fee: float = 0.0015         # 托管费 0.15%/年
    perf_fee: float = 0.00              # 业绩提成 0%（公募不收取）
    max_participation: float = 0.10     # 容量估算：单票不超日均成交额 10%

    # ---- 基准 ----
    # 主基准 = 中证500（benchmark.csv，已核验为 000905）
    # 对照 = 沪深300（csi300_daily.csv），考核提纲要求列出
    benchmark_file: str = "benchmark.csv"
    # 对照口径 = 中证500 全收益指数（H00905，分红再投资）。价格指数不含分红，
    # 而组合收益是后复权的（含分红），因此「对价格指数的超额」包含分红收益。
    # 两种口径同时披露（benchmark_convention.csv），考核以价格指数为主、
    # 全收益口径如实并列——不选着好看的报。
    tri_benchmark_file: str = "csi500_total_return.csv"
    alt_benchmark_file: str = "csi300_daily.csv"


CFG = Config()

# 需要载入的日度字段（沪深合并面板，由 download_csi500.py 生成）
FIELDS = [
    "close", "open", "high", "low", "adj_factor", "pb", "circ_mv",
    "vol", "amount", "turnover_rate",
]

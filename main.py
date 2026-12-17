"""挂科风险预测
======================

用法：
    python main.py            # 交互菜单
    python main.py all        # 一键跑完：造样本 -> 训练 -> 看结果
    python main.py data       # 只进行特征工程
    python main.py train      # 只训练模型（需要先跑 data）
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import evaluate as ev          # noqa: E402
import models                  # noqa: E402
import prepare                 # noqa: E402

DATA_DIR = ROOT / "data"
SAMPLES = DATA_DIR / "samples.csv"

# 10 个特征
FEATURES = [
    "hist_courses", "hist_mean", "hist_fail_count", "hist_fail_rate",
    "last_mean", "trend", "rank_pct", "load_credits",
    "course_fail_rate", "hist_absent",
]

# 按年级切分：老生训练，新生测试
TRAIN_COHORTS = ["16", "17", "18", "19", "20", "21"]
VAL_COHORTS = ["22"]
TEST_COHORTS = ["23"]


def banner(title: str) -> None:
    """打印分节标题。"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def note(text: str) -> None:
    """打印讲解文字，左侧加竖线，和普通输出区分开。"""
    for line in text.splitlines():
        print(f"  │ {line}" if line.strip() else "  │")


# ---------------------------------------------------------------------------
# 第 1 步：造样本
# ---------------------------------------------------------------------------
def step_data() -> None:
    """读取原始成绩单，清洗，造出 10 个特征，保存成 samples.csv。"""
    t0 = time.time()
    banner("第 1 步 · 把修课记录变成建模样本")

    raw = prepare.load_raw(str(ROOT.parent))

    records = prepare.clean(raw)


    samples = prepare.build_samples(records)

    banner("模型输入的数据的特征如下：")

    for name, desc in [
        ("hist_courses", "历史修读门数：读了多少课"),
        ("hist_mean", "历史学分加权均分：过去考得怎么样"),
        ("hist_fail_count", "历史挂科门数：以前挂过几门"),
        ("hist_fail_rate", "历史挂科率：挂科占比"),
        ("last_mean", "上一学期均分：最近的状态"),
        ("trend", "上一学期 − 上上学期：成绩在升还是在降"),
        ("rank_pct", "同年级同期排名百分位：在人群中的位置"),
        ("load_credits", "目标学期学分：这学期的学业负担"),
        ("course_fail_rate", "目标课程的历史挂科率：这学期的课好不好过"),
        ("hist_absent", "历史缺考次数：学习态度的代理指标"),
    ]:
        print(f"    {name:18s} {desc}")

    print("\n  各年级样本量与挂科率：")
    report = samples.groupby("级").agg(
        样本数=("是否挂科", "size"),
        挂科率=("是否挂科", "mean"))
    print(report.round(4).to_string())

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    samples.to_csv(SAMPLES, index=False, encoding="utf-8-sig")
    print(f"\n  [OK] 已保存 {SAMPLES}")
    print(f"  耗时 {time.time() - t0:.1f}s")


def _load_samples() -> pd.DataFrame:
    """读取上一步生成的样本表。

    返回：
        样本 DataFrame，每行一个「学生 × 学期」

    异常：
        FileNotFoundError: 还没跑过 step_data() 时抛出，并提示先运行哪条命令
    """
    if not SAMPLES.exists():
        raise FileNotFoundError("找不到样本数据，请先运行：python main.py data")
    return pd.read_csv(SAMPLES)


# ---------------------------------------------------------------------------
# 第 2 步：训练 + 评估
# ---------------------------------------------------------------------------
def step_train() -> None:
    """按年级切分数据，训练 5 个模型，打印对比表。"""
    t0 = time.time()
    samples = _load_samples()
    banner("第 2 步 · 训练 5 个模型并对比")

    # 按年级切分：模拟「用老生训练、预测新生」
    train = samples[samples["级"].astype(str).isin(TRAIN_COHORTS)]
    val = samples[samples["级"].astype(str).isin(VAL_COHORTS)]
    test = samples[samples["级"].astype(str).isin(TEST_COHORTS)]

    note("""
        训练集 16-21 级  →  验证集 22 级  →  测试集 23 级
        """)

    X_train, y_train = train[FEATURES], train["是否挂科"]
    X_val, y_val = val[FEATURES], val["是否挂科"]
    X_test, y_test = test[FEATURES], test["是否挂科"]
    print(f"  训练集 {len(X_train):,} 条（挂科率 {y_train.mean():.1%}）")
    print(f"  验证集 {len(X_val):,} 条（挂科率 {y_val.mean():.1%}）")
    print(f"  测试集 {len(X_test):,} 条（挂科率 {y_test.mean():.1%}）\n")

    rows = []
    for name, model in models.build_models().items():
        t = time.time()
        try:
            est, proba_val = models.train_one(model, X_train, y_train, X_val)
        except Exception as exc:
            print(f"  [跳过] {name}: {type(exc).__name__}: {exc}")
            continue

        proba_test = est.predict_proba(X_test)[:, 1]
        m_val = ev.evaluate(y_val, proba_val)
        m_test = ev.evaluate(y_test, proba_test)
        rows.append({
            "模型": name,
            "耗时(秒)": round(time.time() - t, 1),
            "验证集PR-AUC": m_val["PR-AUC"],
            "验证集Recall@10%": m_val["Recall@Top10%"],
            "测试集PR-AUC": m_test["PR-AUC"],
        })
        print(f"  > {name:10s} 验证集 PR-AUC={m_val['PR-AUC']:.4f}  "
              f"({time.time() - t:.1f}s)")

    table = (pd.DataFrame(rows)
             .sort_values("验证集PR-AUC", ascending=False)
             .round(4)
             .reset_index(drop=True))

    banner("  结果对比（按验证集 PR-AUC 排序）")
    print(table.to_string(index=False))

    best = table.iloc[0]["模型"]
    print(f"  最优模型：{best}")
    print(f"\n  [OK] 耗时 {time.time() - t0:.1f}s")


def step_all() -> None:
    """按顺序跑完两步。"""
    step_data()
    step_train()
    banner("全部完成")


def main() -> None:
    """解析命令行参数，或显示交互菜单。"""
    step = sys.argv[1] if len(sys.argv) > 1 else "menu"

    if step == "menu":
        print("\n" + "=" * 46)
        print("  挂科风险预测 · 简化版")
        print("=" * 46)
        print("""
              1. all     一键执行
              2. data    数据处理、特征工程
              3. train   训练模型
            """)
        choice = input("请输入编号（回车 = 1）：").strip() or "1"
        step = {"1": "all", "2": "data", "3": "train"}.get(choice, "all")

    if step == "all":
        step_all()
    elif step == "data":
        step_data()
    elif step == "train":
        step_train()
    else:
        print(f"未知步骤：{step}，可选 all / data / train")


if __name__ == "__main__":
    main()

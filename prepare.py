"""数据处理：读成绩单 -> 清洗 -> 构造 10 个特征。

**造特征时，只能用「目标学期之前」的数据。**

"""
from __future__ import annotations

import glob
import os
import re
import warnings

import numpy as np
import pandas as pd

# 等级制成绩的通过 / 不通过写法
LEVEL_PASS = {"优", "良", "中", "及格", "合格"}
LEVEL_FAIL = {"不及格", "不合格"}

# 这些标记说明成绩未知，不能算挂科也不能算通过
FLAG_UNKNOWN = {"缺考", "缓考", "免修", "免考", "取消考试资格"}


# ---------------------------------------------------------------------------
# 1. 读取原始数据
# ---------------------------------------------------------------------------
def load_raw(raw_dir: str) -> pd.DataFrame:
    """读取目录下所有 .xls 成绩单，拼成一张长表。

    参数：
        raw_dir: 成绩单所在目录，例如 D:/成绩

    返回：
        长表，一行 = 一个学生 × 一门课 × 一次考试。
        比原始文件多三列：
            级     年级，从路径里的「XX级」推断
            专业   从文件夹名推断，如 "23级软工成绩" -> "软工"
            源文件 便于追溯

    支持多专业混在同一目录下,例如：
        D:/成绩/
        ├── 23级软工成绩/      -> 级=23, 专业=软工
        ├── 23级网络工程成绩/  -> 级=23, 专业=网络工程
        └── 23级艺术类成绩/    -> 级=23, 专业=艺术类
    """
    files = sorted(glob.glob(os.path.join(raw_dir, "*", "*.xls")))
    if not files:
        raise FileNotFoundError(f"在 {raw_dir} 下没有找到 .xls 文件")

    frames = []
    for path in files:
        df = _read_excel(path)
        # 年级从路径里取，比如 "23级软工成绩/23级1班.xls" -> "23"
        match = re.search(r"(\d+)级", path)
        df["级"] = match.group(1) if match else "未知"
        # 专业从文件夹名取：去掉开头的「23级」和结尾的「成绩」
        df["专业"] = _extract_major(path)
        df["源文件"] = os.path.basename(path)
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    majors = data["专业"].value_counts().to_dict()
    print(f"  读取 {len(files)} 个文件，{len(data):,} 条修课记录，"
          f"{data['学号'].nunique():,} 名学生")
    print(f"  专业分布：{majors}")
    return data


def _extract_major(path: str) -> str:
    """从文件路径中提取专业名。

    规则：取上一级文件夹名，去掉开头的「数字+级」和结尾的「成绩」。

    例如：
        D:/成绩/23级软工成绩/23级1班.xls     -> "软工"
        D:/成绩/23级网络工程成绩/23级1班.xls -> "网络工程"
        D:/成绩/23级艺术类成绩/23级1班.xls   -> "艺术类"

    参数：
        path: .xls 文件的完整路径

    返回：
        专业名；无法识别时返回 "未知"
    """
    folder = os.path.basename(os.path.dirname(path))
    major = re.sub(r"^\d+级", "", folder)      # 去掉 "23级"
    major = re.sub(r"成绩$", "", major)         # 去掉结尾的 "成绩"
    return major.strip() or "未知"


def _read_excel(path: str) -> pd.DataFrame:
    """读取单个 .xls 文件（顺便屏蔽老格式带来的刷屏告警）。"""
    _silence_xlrd()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.read_excel(path, engine="xlrd")


def _silence_xlrd() -> None:
    """把 xlrd 的日志出口指向空设备。"""
    global _DEVNULL
    if _DEVNULL is not None:
        return
    try:
        import inspect
        import xlrd
        import xlrd.compdoc as compdoc

        _DEVNULL = open(os.devnull, "w", encoding="utf-8")
        for func in (xlrd.open_workbook, compdoc.CompDoc.__init__):
            defaults = func.__defaults__
            if not defaults:
                continue
            params = [p for p in inspect.signature(func).parameters.values()
                      if p.default is not inspect.Parameter.empty]
            func.__defaults__ = tuple(
                _DEVNULL if p.name == "logfile" else v
                for p, v in zip(params, defaults)
            )
    except Exception:
        _DEVNULL = None


_DEVNULL = None


# ---------------------------------------------------------------------------
# 2. 清洗：判断挂科、剔除补考重修
# ---------------------------------------------------------------------------
def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """判断每条记录是不是挂科，并剔除补考/重修记录。

    判定规则（从上到下，后面的覆盖前面的）：
        1. 数值成绩 >= 60 -> 通过；< 60 -> 挂科
        2. 等级制文字：优/良/中/及格/合格 -> 通过；不及格/不合格 -> 挂科
        3. 缺考/缓考/免修/取消资格 -> 成绩未知

    然后只保留「考试性质 = 正常考试」的记录。

    参数：
        raw: load_raw() 的返回值

    返回：
        清洗后的长表，新增三列：
            挂科      1=挂科，0=通过
            score_num 数值成绩（等级制为 NaN）
            sem_key   学期的整数序号，用于比较先后
    """
    df = raw.copy()

    score = pd.to_numeric(df["总成绩"], errors="coerce")
    grade = df["总成绩"].astype(str).str.strip()
    flag = df["成绩标志"].fillna("").astype(str).str.strip()

    # 先全部设为未知
    fail = pd.Series(np.nan, index=df.index)

    # 数值成绩
    fail[score.notna()] = (score[score.notna()] < 60).astype(float)

    # 等级制成绩
    fail[grade.isin(LEVEL_FAIL)] = 1.0
    fail[grade.isin(LEVEL_PASS)] = 0.0

    # 异常标记覆盖前面的判定
    fail[flag.isin(FLAG_UNKNOWN)] = np.nan

    df["挂科"] = fail
    df["score_num"] = score
    df["sem_key"] = semester_key(df["开课学期"])

    # 只保留正常考试（首次修读）
    exam = df["考试性质"].fillna("正常考试").astype(str).str.strip()
    df = df[(exam == "正常考试") & df["挂科"].notna()].copy()
    df["挂科"] = df["挂科"].astype(int)

    print(f"  清洗后保留 {len(df):,} 条首次修读记录，"
          f"其中挂科 {int(df['挂科'].sum()):,} 条")
    return df


def semester_key(series: pd.Series) -> pd.Series:
    """把 '2023-2024-1' 这样的学期编码转成整数，方便比较先后。

    转换规则：序号 = 起始年份 × 2 + (学期位 − 1)
        2023-2024-1 -> 4046
        2023-2024-2 -> 4047
        2024-2025-1 -> 4048
    """
    text = series.astype(str).str.strip()
    parts = text.str.extract(r"^(\d{4})-(\d{4})-(\d)$")
    return parts[0].astype(int) * 2 + (parts[2].astype(int) - 1)


# ---------------------------------------------------------------------------
# 3. 造样本：长表 -> 一行一个「学生 × 学期」
# ---------------------------------------------------------------------------
def build_samples(records: pd.DataFrame, min_history: int = 3) -> pd.DataFrame:
    """把长表转成建模样本。

    一行 = 一个学生在某个学期开学时的状态，用来预测他这学期会不会挂科。

    参数：
        records:     clean() 的返回值
        min_history: 历史修课门数不足这么多就不建模（新生没有历史，无从预测）

    返回：
        每行包含 10 个特征 + 1 个标签（是否挂科）

    10 个特征的含义：
        hist_courses      历史修读门数        —— 读了多少课
        hist_mean         历史学分加权均分    —— 过去考得怎么样
        hist_fail_count   历史挂科门数        —— 以前挂过几门
        hist_fail_rate    历史挂科率          —— 挂科比例
        last_mean         上一学期均分        —— 最近状态
        trend             上一学期 − 上上学期 —— 成绩在升还是在降
        rank_pct          同年级同期排名百分位 —— 相对位置
        load_credits      目标学期学分        —— 这学期学业负担
        course_fail_rate  目标课程历史挂科率  —— 这学期的课好不好过
        hist_absent       历史缺考次数        —— 学习态度的代理指标
    """
    # 课程难度查找表：每门课在每个学期「之前」的历史挂科率
    course_rate = _course_fail_rate_table(records)

    samples = []
    for (sid, cohort, major), g in records.groupby(["学号", "级", "专业"], sort=False):
        g = g.sort_values("sem_key")

        # 先把这个学生的每个学期汇总成一行（最多 8 行的小表），
        # 后面算历史特征时只需在这个小表上切片，比反复过滤原始长表快得多
        sem_table = _semester_table(g)

        for i, (sem_key, cur) in enumerate(g.groupby("sem_key", sort=True)):
            # ★ 核心一行：只用目标学期之前的记录 ★
            hist = sem_table.iloc[:i]
            if len(hist) == 0 or hist["门数"].sum() < min_history:
                continue

            # ---- 历史成绩 ----
            total_credits = hist["有效学分"].sum()
            hist_mean = (hist["学分成绩"].sum() / total_credits
                         if total_credits > 0 else np.nan)

            # ---- 最近状态与趋势 ----
            last_mean = _mean_of(hist.iloc[-1])
            prev_mean = _mean_of(hist.iloc[-2]) if len(hist) >= 2 else np.nan
            trend = last_mean - prev_mean

            # ---- 目标学期的课程难度（按学分加权）----
            rates = cur["课程名称"].map(
                lambda c: course_rate.get((major, c, sem_key), np.nan))
            load_credits = cur["学分"].fillna(0).sum()
            has_rate = rates.notna()
            course_fail_rate = (np.average(rates[has_rate],
                                           weights=cur.loc[has_rate, "学分"].fillna(1))
                                if has_rate.any() else np.nan)

            samples.append({
                "学号": sid,
                "级": cohort,
                "专业": major,
                "开课学期": cur["开课学期"].iloc[0],
                "sem_key": sem_key,
                "hist_courses": int(hist["门数"].sum()),
                "hist_mean": hist_mean,
                "hist_fail_count": int(hist["挂科数"].sum()),
                "hist_fail_rate": float(hist["挂科数"].sum() / hist["门数"].sum()),
                "last_mean": last_mean,
                "trend": trend,
                "load_credits": load_credits,
                "course_fail_rate": course_fail_rate,
                "hist_absent": int(hist["缺考数"].sum()),
                "是否挂科": int(cur["挂科"].sum() > 0),
            })

    df = pd.DataFrame(samples)

    # 同年级同期的排名百分位：把绝对分数转成「在人群中的位置」，跨届可比
    # 按 (学期, 专业) 分组：不同专业的评分标准不同，
    df["rank_pct"] = (df.groupby(["sem_key", "专业"])["hist_mean"]
                        .rank(pct=True))

    print(f"  构建了 {len(df):,} 条样本，正样本率 {df['是否挂科'].mean():.1%}")
    return df


def _semester_table(g: pd.DataFrame) -> pd.DataFrame:
    """把一个学生的修课记录按学期汇总成一张小表（每行一个学期）。

    先把每个学期压成一行，后面算「历史特征」时只需要在这个 8 行的小表上切片，

    参数：
        g: 某一个学生的全部修课记录（已按 sem_key 排序）

    返回：
        每行一个学期，列：
            门数        该学期修读门数
            挂科数      该学期挂科门数
            学分成绩    Σ(学分 × 成绩)，算加权均分的分子
            有效学分    Σ 有数值成绩的课程学分，算加权均分的分母
            缺考数      该学期缺考门数
    """
    w = g["score_num"].fillna(0) * g["学分"].fillna(1.0)
    c = g["学分"].fillna(1.0) * g["score_num"].notna()

    return (g.assign(_w=w, _c=c)
             .groupby("sem_key", sort=True)
             .agg(门数=("挂科", "size"),
                  挂科数=("挂科", "sum"),
                  学分成绩=("_w", "sum"),
                  有效学分=("_c", "sum"),
                  缺考数=("成绩标志", lambda s: s.fillna("").eq("缺考").sum()))
             .reset_index())


def _mean_of(row: pd.Series) -> float:
    """从学期汇总表的一行算出该学期的加权均分。

    参数：
        row: _semester_table() 输出的一行，需含「学分成绩」和「有效学分」

    返回：
        加权均分；该学期没有数值成绩时返回 NaN
    """
    if row["有效学分"] <= 0:
        return np.nan
    return float(row["学分成绩"] / row["有效学分"])

def _course_fail_rate_table(records: pd.DataFrame) -> dict:
    """计算「每门课在每个学期之前的历史挂科率」。

    返回：
        字典 {(专业, 课程名称, 学期序号): 历史挂科率}
    """
    stats = (records.groupby(["专业", "课程名称", "sem_key"])
             .agg(n=("挂科", "size"), f=("挂科", "sum"))
             .sort_values(["专业", "课程名称", "sem_key"]))
    # 按 (专业, 课程) 分组，组内按学期累加
    grouped = stats.groupby(["专业", "课程名称"], sort=False)
    stats["prev_n"] = grouped["n"].cumsum() - stats["n"]
    stats["prev_f"] = grouped["f"].cumsum() - stats["f"]
    stats["rate"] = stats["prev_f"] / stats["prev_n"].replace(0, np.nan)
    return stats["rate"].to_dict()
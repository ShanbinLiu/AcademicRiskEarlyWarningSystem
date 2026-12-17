# Academic Risk Early Warning System

**English** | [简体中文](README.zh-CN.md)

This system uses a student's past grades and current course load to predict whether they will fail at least one course this semester. Four Python files handle the entire workflow, from reading and cleaning transcripts to building 10 features and comparing up to 14 models.

The repository does not include student transcripts. Before you run the system, [prepare your own data](#data-preparation) in the format below.

## Dependencies

```bash
# Required
pip install pandas numpy "scikit-learn>=1.10" xlrd
# Optional
pip install xgboost lightgbm
```

| Package | Required? | Purpose |
|---|---|---|
| pandas, numpy | Yes | Load and process data. |
| scikit-learn (1.10 or later) | Yes | Train and evaluate models. The code uses the `alpha` parameter of `LogisticRegression` and the `newton-cd` solver, both introduced in 1.10. Earlier versions fail during training. |
| xlrd | Yes | Read `.xls` transcripts. |
| xgboost, lightgbm | No | The system skips the corresponding model if its package is missing. Other models still run. |

## Data preparation

### Directory layout

Place the transcript folders alongside the project directory. From the project root, the search pattern is `../*/*.xls`. The program reads every matching file.

```text
parent/
├── AcademicRiskEarlyWarningSystem/   Project directory
├── 16级软工成绩/
│   ├── 16级软工1班.xls
│   ├── 16级软工2班.xls
│   └── 16级软工3班.xls
├── ...
└── 23级软工成绩/
    ├── 23级1班.xls
    └── ...
```

### Folder names

Use the pattern `<cohort>级<major>成绩`. Keep the Chinese characters `级` and `成绩` in the folder name. For example, `16级软工成绩` identifies cohort `16` and the software engineering major (`软工`).

- **Cohort** comes from the first sequence of digits followed by `级` in the path. It determines which records go into the training, validation, and test sets.
- **Major** comes from the folder name after removing the cohort prefix and the `成绩` suffix.

You can choose any filename with the `.xls` extension.

### Required columns

Each spreadsheet must use the exact Chinese column headers below. The program ignores other columns.

| Column | Meaning | Example |
|---|---|---|
| `学号` | Unique student ID | — |
| `开课学期` | Semester in `start year-end year-semester number` format | `2023-2024-1` |
| `课程名称` | Course name, used to calculate historical failure rates | `高等数学` (Advanced Mathematics) |
| `总成绩` | Final grade, either a numeric score or a text grade | `85`, `及格` (pass) |
| `成绩标志` | Special status flag. Leave blank for a regular exam. | `缺考` (absent), `缓考` (deferred) |
| `学分` | Course credits | `4` |
| `考试性质` | Exam type, used to distinguish first attempts from resits and repeated courses | `正常考试` (regular exam) |

### Data cleaning

| Record | How the system handles it |
|---|---|
| Numeric grade | Scores below 60 count as failures. Scores of 60 or above count as passes. |
| `优`, `良`, `中`, `及格`, `合格` | Count as passes. Exclude from grade averages. |
| `不及格`, `不合格` | Count as failures. Exclude from grade averages. |
| `成绩标志` is `缺考`, `缓考`, `免修`, `免考`, or `取消考试资格` | Treat the outcome as unknown and discard the record. |
| `考试性质` has a value other than `正常考试` | Discard the record as a resit or a repeated course. |

## Usage

Run these commands from the project root.

| Command | What it does |
|---|---|
| `python main.py` | Open the interactive menu. Choose `1` for the full workflow, `2` for data preparation, or `3` for training. |
| `python main.py all` | Build the features, then train and evaluate the models. |
| `python main.py data` | Build the features and write `data/samples.csv`. |
| `python main.py train` | Train and evaluate the models using an existing `data/samples.csv`. |

The `data` step writes one row per student per semester. Each row contains 10 features, the target label `是否挂科`, and metadata such as `学号` (student ID), `级` (cohort), `专业` (major), and `开课学期` (semester).

The `train` step trains each available model in turn. It prints a comparison table sorted by validation PR-AUC, highest first. The table shows validation PR-AUC, validation Recall@Top10%, test PR-AUC, and elapsed time in seconds for each model.

## Project structure

```text
AcademicRiskEarlyWarningSystem/
├── main.py               Command-line menu and workflow
├── prepare.py            Transcript loading, data cleaning, and feature engineering
├── models.py             Model definitions and training for 14 models
├── evaluate.py           Four evaluation metrics
├── data/                 Generated samples.csv (keep private)
├── README.md             English documentation
└── README.zh-CN.md       Simplified Chinese documentation
```

## Workflow

1. **Load transcripts.** `prepare.load_raw()` combines all spreadsheets into a single table with one row per student, course, and exam attempt.
2. **Clean records.** `prepare.clean()` determines whether each attempt was a pass or a failure and removes resits, repeated courses, and records with unknown outcomes.
3. **Build samples.** `prepare.build_samples()` creates one row per eligible student per semester. `main.py` saves the result to `data/samples.csv`.
4. **Split the data.** `main.py` assigns cohorts to the training, validation, and test sets.
5. **Train and evaluate.** `models.py` trains each model, `evaluate.py` computes the metrics, and `main.py` prints the results.

To prevent **data leakage**, use grades only from semesters before the one you are predicting (the target semester). The only inputs from the target semester are course names and credits. Grades from that semester determine the label. Keep this rule in mind when changing the features or cleaning logic.

## Features

| Feature | Definition |
|---|---|
| `hist_courses` | Number of courses taken before the target semester |
| `hist_mean` | Credit-weighted average grade across all previous semesters |
| `hist_fail_count` | Number of courses failed in previous semesters |
| `hist_fail_rate` | Fraction of previously taken courses that the student failed |
| `last_mean` | Credit-weighted average grade in the previous semester |
| `trend` | Average grade in the previous semester minus the average in the semester before it |
| `rank_pct` | Percentile rank by `hist_mean` among students in the same major and target semester |
| `load_credits` | Total credits for courses taken in the target semester |
| `course_fail_rate` | Credit-weighted average of the historical failure rates for the target semester's courses |
| `hist_absent` | Number of exams missed in previous semesters. The current cleaning step drops `缺考` records, so this count is always zero. |

The label `是否挂科` is `1` if the student failed at least one course in the target semester and `0` otherwise.

By default, a student must have taken at least three courses in earlier semesters to qualify for a sample. To change this threshold, set `min_history` in `prepare.build_samples()`. Each model's `Pipeline` fills missing feature values with the corresponding medians from the training set.

## Data splits

| Set | Cohorts |
|---|---|
| Training | 16–21 |
| Validation | 22 |
| Test | 23 |

The system splits records by enrollment cohort to keep each student's records in a single set. If your dataset covers different cohorts, update `TRAIN_COHORTS`, `VAL_COHORTS`, and `TEST_COHORTS` in `main.py`.

## Models

The model names below match the console output.

| Family | Model | Standardized inputs? | Notes |
|---|---|---|---|
| Baseline | `Dummy(多数类)` | No | Always predicts the majority class |
| Linear model | `LinearReg(线性概率)` | Yes | Custom linear probability model that fits binary labels by least squares |
| Linear model | `LogReg(L2)` | Yes | L2 regularization |
| Linear model | `LogReg(L2,加权)` | Yes | `class_weight="balanced"` |
| Linear model | `LogReg(L1)` | Yes | L1 regularization with `solver="newton-cd"` |
| Naive Bayes | `GaussianNB` | Yes | Gaussian naive Bayes |
| Nearest neighbors | `KNN(k=25)` | Yes | Distance-weighted votes |
| Support vector machine | `SVM(RBF)` | Yes | Radial basis function kernel |
| Decision tree | `DecisionTree` | No | Maximum depth of 5 |
| Bagging | `RandomForest` | No | 400 trees |
| Boosting | `GBDT(sklearn)` | No | Gradient-boosted decision trees |
| Boosting | `XGBoost` | No | Optional dependency |
| Boosting | `LightGBM` | No | Optional dependency |
| Neural network | `MLP(64,32)` | Yes | Two hidden layers with early stopping |

Each model runs in a scikit-learn `Pipeline` that applies median imputation, optional standardization, and then the estimator. The pipeline fits all preprocessing steps on the training set alone. Logistic regression, KNN, SVM, and MLP are sensitive to feature scale, so their pipelines standardize the inputs. Tree models do not require scaling.

To add a model, register it in `build_models()` in `models.py`.

## Evaluation metrics

| Metric | Definition |
|---|---|
| PR-AUC | The primary metric for ranking models. The system summarizes the precision–recall curve using `average_precision_score`. |
| ROC-AUC | Area under the receiver operating characteristic curve, used as a secondary metric. |
| Recall@Top10% | Fraction of all student-semester records with at least one failed course that fall in the highest-risk 10% of samples. |
| Lift@Top10% | Failure rate in the highest-risk 10% of samples divided by the overall failure rate. |

## Multiple majors

Place all transcript folders under the same parent directory. The program extracts each major from its folder name.

```text
parent/
├── AcademicRiskEarlyWarningSystem/
├── 23级软工成绩/        Cohort 23, major 软工 (Software Engineering)
├── 23级网络工程成绩/    Cohort 23, major 网络工程 (Network Engineering)
└── 23级艺术类成绩/      Cohort 23, major 艺术类 (Arts)
```

The system uses the major only to group records for two calculations. The models do not receive it as a separate feature.

| Feature | Grouping |
|---|---|
| `rank_pct` | Rank students within each semester and major. |
| `course_fail_rate` | Calculate historical failure rates separately for each major and course. |

## Troubleshooting

| Message or symptom | What to do |
|---|---|
| `FileNotFoundError: 在 ... 下没有找到 .xls 文件` | No `.xls` files were found. Put the transcript folders alongside the project directory. To change the default search location (`ROOT.parent`), edit the argument to `prepare.load_raw()` in `step_data()` in `main.py`. |
| The program skips an existing file | Only `.xls` files are supported. Use **Save As** to convert `.xlsx` workbooks to `.xls`. |
| `TypeError: LogisticRegression.__init__() got an unexpected keyword argument 'alpha'` | Upgrade scikit-learn with `pip install -U "scikit-learn>=1.10"`. |
| `（未安装 xgboost，跳过）` | XGBoost is missing, so the system skipped it. Run `pip install xgboost lightgbm` to enable both optional models. |
| `找不到样本数据，请先运行：python main.py data` | Run `python main.py data` to generate `data/samples.csv` before training. |
| Training fails after switching datasets | Check that the cohort codes match the default split (16–21, 22, 23). Update the cohort lists in `main.py` to match your data. |

## Privacy

Raw transcripts contain students' names and IDs. The generated `data/samples.csv` also contains student IDs. Store raw transcripts outside the repository and add `data/` to `.gitignore` before committing any changes. Never upload student records to a public repository. Share only aggregate statistics.

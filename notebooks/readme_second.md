# python_notebook_base 批量自适应滤波 Notebook 说明

本文档对应：

```text
D:\python_notebook_base\notebooks\run_batch_adaptive_protocol.ipynb
```

## 路径

统一工程根目录：

```text
PROJECT_ROOT = D:\python_notebook_base
SRC_DIR = PROJECT_ROOT\src
TESTDATA_DIR = PROJECT_ROOT\testdata
OUTPUT_ROOT = PROJECT_ROOT\outputs
```

所有输出都会写入：

```text
outputs\<run_name>\
```

`run_name` 由激活的 target scopes、cascade schemes、adaptive filters、优化目标和数据输入模式自动组成，例如：

```text
motion_only-motion_recovery__ACC3-HF2-CF2-HF2_CF2-HF2_ACC3__lms-volterra-rff_lms__accuracy__split
```

`CLEAN_OUTPUTS=True` 时只允许清空 `PROJECT_ROOT\outputs\<run_name>`，禁止删除 `testdata`、`src`、`notebooks` 或工程根目录。

## 数据命名与运动类型

支持文件名：

```text
multi_<运动类型拼音+数字编号>.csv
multi_<运动类型拼音+数字编号>_ref.csv
```

当前合法运动类型：

```text
tiaosheng, wanju, fuwo, kaihe, bobi
```

例如 `multi_kaihe1.csv` 会解析为：

```text
motion_type = kaihe
motion_index = 1
motion_id = kaihe1
```

未配对 CSV 会写入 `unpaired_samples.csv`，不进入 QC 或训练。

## QC 规则

QC 只检查每个多通道运动文件前 10 秒的 `Ut1(mV)` 和 `Ut2(mV)`：

- 采样率按 100 Hz，前 10 秒共 1000 点；
- 分别做 4 阶多项式基线拟合，并从原始信号减去基线；
- 计算高频残差 STD；
- 任一路 STD > 2.5 mV，判坏；
- 两路 STD 比例 > 3，判坏；
- 大于 3 倍 STD 的离群点比例一者大于另一者 3 倍以上，且两者离群比例不都同时小于 3%，判坏。

`bad_samples.csv` 包含 `group_id`、`motion_type`、`data_file`、`ref_file`、`reason`、两路 STD、两路离群点数量和两路离群比例。

## 预处理

协议预处理流程：

- 时间轴按 `fs_origin` 从 0 重建；
- 缺失值线性/近邻插值；
- PPG 毛刺处理；
- `CF1 = Uc1 / (Ut1 - Uc1)`；
- `CF2 = Uc2 / (Ut2 - Uc2)`；
- 输出 13 路信号：PPG 三路、HF 两路、CF 两路、ACC 三路、Gyro 三路；
- 分类型带通并用 `filtfilt` 零相位滤波；
- 用 `resample_poly` 重采样到 `Fs_Target`。

主流程会在 `signal_figures` 下输出每组运动的完整 13 路信号图和运动段 13 路带通信号图。每张图包含 HF、CF、PPG、ACC、Gyro 五个子图。

## TargetScope

当前支持 3 种训练段：

- `motion_only`：只包含运动段；
- `motion_recovery`：包含运动段和恢复段；
- `motion_post10`：包含运动段和运动结束后 10 秒，若不足 10 秒则到文件末尾。

运动/静息/恢复分段仍使用三轴 ACC 合模长、前 30 秒校准、3 倍 STD 阈值、TW 秒窗口和 1 秒步长。

## 自适应滤波器

当前支持 3 种 `adaptive_filter`：

- `lms`：现有非因果 LMS；
- `volterra`：二阶 Volterra 自适应滤波，二阶项只取最近 `M2` 个 tap；
- `rff_lms`：普通 Random Fourier Feature LMS，随机特征由 deterministic `rff_seed` 固定。

RFF-LMS 的 `rff_seed` 写入 trial params、trial history、JSON/CSV 和缓存键。

## 搜索空间与优化目标

公共搜索项包含 `Fs_Target`、`TW`、`Kstop`、`max_order`、`M_base`、`C_scale`、`K_max`、频谱惩罚参数、`smooth_win_len`、HR 范围和 slew 参数，其中 `smooth_win_len` 包含 9。

滤波器专属搜索项：

- LMS：`LMS_Mu_Base = [0.008, 0.01, 0.012]`
- Volterra：`LMS_Mu_Base`、`alpha_u = [0.01, 0.05, 0.1, 0.2]`、`M2 = [2, 3, 4, 5]`
- RFF-LMS：`LMS_Mu_Base = [0.006, 0.008, 0.01]`、`rff_D = [50, 100, 200, 300]`、`rff_sigma = [0.1, 0.5, 1.0, 2.0, 5.0]`

优化目标：

- `objective_mode="aae"`：最小化 adaptive AAE；
- `objective_mode="accuracy"`：最小化 `100 - adaptive_acc_pct`；
- `accuracy` 定义为目标段内 `abs_err <= 5.0 bpm` 的窗口比例乘以 100。

训练进度会同时记录当前 AAE、accuracy、objective mode 和 objective value。

## 参考信号来源

`CascadeScheme` 保留 7 类：

```text
ACC3, HF2, CF2, HF2_CF2, CF2_HF2, ACC3_HF2, HF2_ACC3
```

每个参考信号来源都可以独立设置 `n_trials` 和 `n_repeats`。没有第 8 类。

## 按运动类型训练

批处理按 `motion_type` 分组训练。这里的“train”不是传统模型拟合；每个 trial 只是评估一组超参数，自适应滤波器权重在窗口内在线更新，不跨文件保存。

支持两种数据输入模式：

- `DATA_SPLIT_MODE="split"`：每个 motion_type 固定随机种子划分 train/val/test；objective 只使用 validation 集，总结记录 train 和 test 指标；
- `DATA_SPLIT_MODE="all_train"`：同一 motion_type 的所有好样本同时作为 train 和 test；objective 使用 train 集。

若某个运动类型好样本不足以按 `VAL_GROUPS_PER_TYPE` 和 `TEST_GROUPS_PER_TYPE` 划分，会停止该训练单元格并给出明确错误。

## 输出结构

每个 `motion_type` 输出：

```text
split_files.csv
mode_summary_aae.csv
mode_summary_accuracy.csv
per_group_aae.csv
per_group_accuracy.csv
best_params_lms.csv
best_params_volterra.csv
best_params_rff_lms.csv
best_params_all.json
bayes_curve_data.csv
bayes_curve.png
```

所有运动类型完成后，`outputs\<run_name>\final_summary` 输出 6 个跨运动类型汇总表：

```text
motion_only_test_aae.csv
motion_only_test_accuracy.csv
motion_recovery_test_aae.csv
motion_recovery_test_accuracy.csv
motion_post10_test_aae.csv
motion_post10_test_accuracy.csv
```

如果某个 TargetScope 未激活，对应 CSV 仍会创建为空表并写入表头。

主训练流程只输出 QC 表、运动类型识别表、每个 motion_type 的汇总表、贝叶斯训练曲线图和 CSV、最终跨运动类型汇总表。主训练流程不输出 HR 对比图。

## 手动重画最佳参数

Notebook 末尾提供“手动重画最佳参数”章节，输入：

```text
SENSOR_CSV_PATH
REF_CSV_PATH
TARGET_SCOPE
CASCADE_SCHEME
ADAPTIVE_FILTER
BEST_PARAM_CSV_PATH
OUTPUT_DIR
```

该单元格会重新运行单个样本的预处理、分段、对齐、Fmove、baseline HR 和 adaptive HR，并输出：

- 图 A：训练段真实 HR、未去伪影 PPG baseline、adaptive HR；
- 图 B：全局真实 HR、未去伪影 PPG baseline、训练段 adaptive HR 与非训练段 Hamming FFT HR。

HR 曲线只在这个手动重画流程输出。

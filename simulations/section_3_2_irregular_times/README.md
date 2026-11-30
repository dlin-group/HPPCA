# Subject-specific irregular visit times

这是原文 §3.2 方法比较的补充设计，对应 AE 第 5 条和 Reviewer 2 Major 2(a)。本目录保留独立的实验入口，拟合时复用现有 HPPCA 和 comparison 代码。

## 时间怎么生成

每人固定 **J=5 或 J=10 次计划访视**。名义时间为 `c_j=10j`，主设置的窗口半宽为 `h=4`：

\[
a_j=\max(10,10j-h),\qquad b_j=\min(10J,10j+h),\qquad
t_{ij}\overset{\mathrm{ind}}{\sim}\operatorname{Uniform}(a_j,b_j).
\]

所有受试者、所有访视分别独立抽样，时间生成独立于静态严重程度、动态过程的随机创新、测量误差和缺失机制。窗口要求 `0≤h<5`，因而相邻窗口不重叠，时间天然严格递增，不需要通过排序把不同访视重新编号。

J=5、h=4 时的窗口为：

| 计划访视 | 名义时间 | 随机窗口 |
|---|---|---|
| 1 | 10 | [10,14] |
| 2 | 20 | [16,24] |
| 3 | 30 | [26,34] |
| 4 | 40 | [36,44] |
| 5 | 50 | [46,50] |

时间单位沿用原模拟。边界窗口截短，以保留共同允许的随访范围 `[10,10J]`；每人的实际首末时间及实际随访长度也会略有变化。不能声称所有窗口都关于名义时间对称。`--jitter-half-width 0` 可得到规则时间作为开发对照。

**这一组只改变访视时间，不随机生成计划次数。** AE/R2 的该条意见没有明确要求 J_i 也随机。按条目 MCAR 遮盖后，某次访视若所有结局都缺失，其实际观测次数会减少；在 p=50、缺失率 0.1–0.5 时，这种情况很少。这不是关于随机次数或 informative dropout 的实验，后续 MAR/MNAR 模块另做。

## 在真实时间上生成数据

1. 先生成完整的 `(n,J)` 时间矩阵。
2. 对每个受试者计算其自己的 `K_i[j,k]=exp(-(t_ij-t_ik)^2/(2 ell^2))`，据此采样动态因子。
3. 用原 HPPCA 的静态/动态载荷结构生成完整响应和无噪声 signal。
4. 最后独立生成按条目 MCAR 的 mask；所有方法共享同一份观察数据和评价位置。

这里不使用规则时间生成的响应重新贴上随机时间标签。GP 过程与生成时的实际时间相匹配。

默认 `n=1000,p=50,d1=d2=2,J=5,σ²=0.25,ell=10,rate=0.1`。J=10 的论文配对设置需显式指定 `--d1 4 --d2 4`。缺失率建议保留 0.1/0.3/0.5，每组合 100 个 replicate。六个独立 RNG stream 分别用于时间、载荷、Z1、Z2 创新、噪声和 mask；更改缺失率不改变完整数据，更改 h 不改变载荷、Z1、噪声或 mask。该 RNG 方案与 0_3 不同，相同 seed 不代表与 0_3 的数据配对。

## 运行

以下命令在 HPPCA 包根目录执行，使用安装了 simulation 依赖的 Python。先查看设置，不生成文件、不拟合：

```bash
python simulations/section_3_2_irregular_times/simulate_and_fit_irregular.py \
  --J 5 --jitter-half-width 4 --describe-design
```

只生成数据和时间表：

```bash
python simulations/section_3_2_irregular_times/simulate_and_fit_irregular.py \
  --n 1000 --J 5 --p 50 --d1 2 --d2 2 --rate 0.3 --seed 1 \
  --jitter-half-width 4 --generate-only --savepath sim_results/irregular_times
```

小规模通路检查（少量迭代不作为准确性或收敛结果）：

```bash
python simulations/section_3_2_irregular_times/simulate_and_fit_irregular.py \
  --n 35 --J 5 --p 5 --d1 1 --d2 1 --rate 0.3 --seed 1 \
  --iter 6 --n_cpus 1 --lfm_rank 2 --lfm_max_iter 40 \
  --lfm_rscript /path/to/Rscript --lfm_r_library /path/to/R/library \
  --savepath sim_results/irregular_check
```

默认运行 HPPCA、PPCA、两种 mFPCA 和 LFM-mFACEs。使用 `--methods` 可以只跑指定方法；匹配设置、源码、环境和数据的成功拟合会直接复用。默认 LFM 的固定 L 为 `d1+d2`、PVE=0.95、样条基维数为 J，因此正式两种 panel 分别为 L=4/q=5 和 L=8/q=10，不启用 rank CV。可用明确的 `--lfm_rank`、`--lfm_basis_size` 覆盖。固定 L 仍不等于不同方法已经匹配全部有效容量。

已有本目录格式的数据可通过 `--dataset_npz PATH` 复用，其元数据决定数据设置。`--overwrite` 只明确重拟合所请求的方法，不重新生成输入数据。生成器源码有变化时，原数据仍可通过这个显式参数使用。

该 Python 入口不调用 sbatch。批处理脚本 `code/0_5_submit_irregular_times.sh` 已于 2026-09-29 提交为 job `2878066`，使用独立冻结源码；提交记录和 38 个源文件快照位于 `sim_results/irregular_20260929_section3_2/_submission/`。

## 0_5 批处理设置

0_5 只包含 0_4 的 RBF 场景：两组 `(J,d1,d2)=(5,2,2)/(10,4,4)`、MCAR 0.1/0.3/0.5、各 100 个 seed，共 600 个任务。每个任务在新生成的实际时间上产生一份数据，依次拟合 HPPCA、PPCA、两种 mFPCA、LFM-mFACEs。`PPCA_iid` 是比较方法的名字，不代表增加 IID 数据生成场景。

Slurm 设置为 `1-600%300`、每任务 3 CPU、32 GB、72 小时；内存是待资源试跑核对的预留值。该实验生成新的不规则时间数据，没有设置对 0_3/0_4 的任务依赖。脚本支持 `HPPCA_PACKAGE_DIR` 指向提交时冻结的源码。

在项目根目录检查网格和具体命令，不拟合、不提交：

```bash
bash code/0_5_submit_irregular_times.sh --list-grid
bash code/0_5_submit_irregular_times.sh --dry-run 301
```

结果默认位于 `sim_results/irregular_20260929_section3_2/<case>/`。0_5 显式使用 `--discard-data-after-success`：拟合期间各方法共用一份 `dataset.npz`，**五种方法全部完成后自动删除 dataset.npz 和 visit_times.csv**，不长期保存这两份输入文件。结果 CSV、拟合输出、计时、日志继续保留；`dataset_manifest.json` 保留场景参数、seed、RNG 方案、生成器与数据 SHA256、清理状态和时间。

“完成”指方法已输出结果，不等于算法已收敛；未收敛标记仍保留。任一方法报错或任务中断时不清理输入，便于补跑。该选项不能用于 `--dataset_npz` 指定的外部输入、仅生成数据或部分方法调用，从而不会删除调用者已有文件。直接使用 Python 入口而不指定清理选项时仍保留数据。

同一任务再次运行会按原设置和 seed 重建输入，先核对生成器和原文件 SHA256，再复用匹配的已完成拟合并再次清理输入；不会因为数据已清理而强制重新拟合。生成器或环境变化导致校验不匹配时明确停止。`dataset_path` 在清理后是原输入位置，是否仍在磁盘以 manifest 的 `dataset_state` 为准。需要单独恢复输入时，可在原设置下用 `--generate-only`，不添加清理选项。

详细 task、Python stdout/stderr、`/usr/bin/time -v` 与脚本副本保存在 `sim_log/log_irregular_20260929_section3_2/<case>/`，Slurm 输出为 `sim_log/irregular_<array_job_id>_<task_id>.out`；原有逐阶段日志仍在结果目录 `logs/` 下。失败退出码会传回 Slurm，已有数据与其他成功方法的结果保留。完整匹配的成功拟合可续用；如果 HPPCA 中途失败，它的单独重试可指定 `--methods HPPCA --overwrite`，不会要求重跑其他方法。

路径可通过 `HPPCA_IRREGULAR_PYTHON`、`HPPCA_IRREGULAR_RESULTS_ROOT`、`HPPCA_IRREGULAR_LOG_ROOT` 以及原有 R 路径环境变量覆盖。0_4 task ID 仅用于核对场景参数，并不代表新旧数据使用共同随机数或配对。

## 拟合接口与初始化

- **HPPCA**：输入 long DataFrame，保留各人真实时间；最终按每人的目标时间做 GP 条件预测，包括完全缺失的访视和受试者。
- **初始化**：默认 `--irregular_init visit_windows`。先把观察到的响应按已有名义访视窗口组织，调用原 algo1 得到起点，再通过 HPPCA 的 `init_method="provided"` 输入这些初值。所有 EM 更新、likelihood、EDF 和预测使用实际时间。初值近似不使用隐藏响应或真实参数；记录为 `visit_window_algo1`，耗时计入 initialization 与总耗时。
- **为何需要这个初始化选项**：原生 long-format algo1 在所有不同时间的并集上构造协方差/差分矩阵。连续时间的并集可接近 nJ，使初始化产生很大的矩阵。窗口初始化保留 J=5/10 的初始计算规模。它是明确记录的初始化近似，不宣称与原生不规则时间 algo1 等价。`--irregular_init actual_times` 保留原生路径用于小规模检查；`--init_method random` 也可单独比较。
- **mFPCA**：FDApy 的 irregular data 使用每人实际观测时间，重构插值到每人自己的目标时间；保留原有 covariance/inner-product 算法、维数和评分规则。完全未观测的 subject-outcome curve 仍使用原 wrapper 的零值占位，数量与策略记录在 JSON；这是一项已有局限，不代表原生条件预测。
- **LFM-mFACEs**：复用已有 `(n,J)` 时间接口，在连续实际时间上估计协方差和预测。q 显式设为 5/10，以保持与 0_4 的实际基维数一致。

HPPCA 原 EM 更新、停止规则和 preceding-E-step posterior 返回约定未改变。已有一维规则时间模式仍可使用；已提交的 0_3/0_4 运行冻结源码，不受工作目录中的新增代码影响。

## 保存什么

每个场景的独立目录包括：

- `dataset.npz`：拟合期间的完整/观察响应、signal、mask、实际/名义时间、窗口上下界、W/Z 真值；0_5 全部方法完成后删除，失败时保留。
- `dataset_manifest.json`：长期保留场景参数、seed、RNG 方案、数据 hash、生成器记录及输入清理状态。
- `visit_times.csv`：运行中查看每人的计划/实际观测次数和时间；0_5 全部方法完成后删除，失败时保留。
- `hppca/`、`comparison/`：复用原入口的预测/模型 NPZ、结果 CSV、likelihood trace、运行 JSON 和 R 协方差中间文件。
- `logs/`、`run_*.json`：保留各次调用的完整参数、Python 日志、成功/失败状态和环境；失败也保留成功方法的结果。

结果同时包括 missing-response / signal MSE、MAE、覆盖率、总耗时与已有分阶段计时、内存、收敛状态、HPPCA 参数恢复；额外写入时间设计与 h。CSV 的 `fit_predict_seconds` 是 wall-clock time，HPPCA 的 E/M 累计时间以及 LFM 的 R/优化/预测时间继续保存。生成/载入与最终评价写盘不计入方法拟合时间。默认 3 CPU：HPPCA 三个 E-step worker 各一个数值库线程，comparison 数值库最多三个线程。

## 验证与正式运行边界

开发检查在包外的 `code/simulation_checks/`：

- `check_irregular_times.py`：独立窗口抽样与固定次数、规则时间极限、独立 RNG/嵌套 mask、非法设计/损坏数据、与完整高斯条件公式核对预测、提供初值的生效与校验。
- `run_irregular_integration_checks.py`：实际运行两种 J 的五种方法；检查空受试者/访视/结局、计时与共同数据 hash、完整预测覆盖、成功拟合不重跑，以及与 0_3 冻结源码的规则时间数值一致性。

小规模检查不是正式 simulation 结果。n=1000/p=50 的资源需求尚未验证。特别是 FDApy 1.0.3 的协方差路径仍会在观察时间并集上构造数组，真实连续时间会增加成本；记录 `observed_time_union_max`，正式提交前要先测量内存和耗时。目前没有通过重分箱或粗化实际时间来隐藏这一成本。

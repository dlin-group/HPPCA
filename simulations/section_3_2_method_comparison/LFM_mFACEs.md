# LFM-mFACEs：来源、模型与稀疏观测适配

实现日期：2026-09-28。正式入口是原有的 `simulate_and_fit_comparison_models.py`，新增方法名 `LFM_mFACEs`。这是**基于两篇论文的两阶段稀疏观测适配**，不能在论文中写成直接运行了作者未经修改的 FLFM 软件。小规模验证与正式 100-replicate 实验应分开报告。

## 1. 复用的软件与新增代码

| 来源 | 本实现中的作用 |
|---|---|
| Ruonan Li & Luo Xiao (2023), *Latent Factor Model for Multivariate Functional Data*, [DOI](https://doi.org/10.1111/biom.13924)；[作者 FLFM 代码](https://github.com/rli20ST758/FLFM/tree/01ad7128250aeea1caecf24bde128aa5796ba43a) | 使用其 LFM 模型、协方差最小二乘思想和 shared/individual PVE 约定。核对了 `FLFM.R`、`Renew_C.R`、`Renew_beta.R`、`Renew_G_sigma.R` 和预测代码。该仓库是 R 脚本，不是这里直接调用的稀疏数据 R 包。 |
| Cai Li, Luo Xiao & Sheng Luo (2020), *Fast covariance estimation for multivariate sparse functional data*, [DOI](https://doi.org/10.1002/sta4.245)；[mfaces 包](https://cran.r-project.org/package=mfaces)、[作者仓库](https://github.com/cli9/mfaces) | **实际调用** `mfaces` 0.1-4 的 `mface.sparse()` 算法及其 `face` 均值估计、P-spline 协方差平滑和快速 subject-level iGCV。包许可为 GPL-3，作者和许可保持归原软件。 |
| `mfaces_covariance.R` | 将观测记录交给上述 R 包，局部修正缺失受试者索引和共同样条基，返回均值、信号协方差、噪声及可重用模型。 |
| `lfm_mfaces.py` | 新增协方差形式的 LFM 分解、因子数交叉验证和仅基于已观测坐标的条件预测；使用 NumPy/SciPy。 |

作者 FLFM 实现接受完整的 `subject × time` 矩阵，更新公式直接计算完整曲线的乘积。其 `sparse=TRUE` 指 **beta 载荷稀疏**，不是支持缺失观测。本实现因此没有把缺失值填零后调用 FLFM，也没有把单独的 mFACEs 输出改名为 LFM。

实际固定的新增 R 依赖为 `mfaces 0.1-4`、`face 0.1-8`、`matrixcalc 1.0-6`；安装脚本另固定 `jsonlite 2.0.0`。R、Matrix、mgcv 和上述包的实际版本随每次结果保存。R 的版本显示会将 `0.1-4` 规范化为 `0.1.4`，二者是同一版本。

## 2. 模型及其与 HPPCA 的区别

用 i 表示受试者、k 表示结局、t 表示时间：

\[
Y_{ik}(t)=\mu_k(t)+\sum_{\ell=1}^{L}\beta_{k\ell}U_{i\ell}(t)
          +V_{ik}(t)+\epsilon_{ik}(t).
\]

- `mu_k(t)`：第 k 个结局的总体平均曲线。
- `U_iℓ(t)`：同一受试者的 L 条共享潜在曲线；每条曲线通过 beta 影响多个结局，是跨结局降维的部分。
- `V_ik(t)`：只属于第 k 个结局的额外随机曲线。
- `epsilon_ik(t)`：测量噪声，方差为结局特异的 `sigma²_k`。

共享过程彼此不相关，结局特异过程彼此不相关，二者与噪声也不相关。于是信号协方差为

\[
K_{kk'}(s,t)=\sum_{\ell=1}^{L}\beta_{k\ell}\beta_{k'\ell}C_\ell(s,t)
             +\mathbf1(k=k')G_k(s,t).
\]

beta 的列满足正交归一约束；C/G 的时间形状由平滑协方差估计获得，不预先指定为 RBF 或 Matérn。

HPPCA 的分解是“时间不变的受试者效应 + 随时间变化的效应”，两部分都通过载荷影响多个结局。LFM 的分解是“跨结局共享的动态曲线 + 各结局特异的动态曲线”，所以不能把 `U` 直接等同于 HPPCA 的 `Z1`，也不能把 `V` 直接等同于 `Z2`。

L 是跨结局共享随机**过程**的数量；V 是结局特异随机效应，不计入 L。可以将 L 与 HPPCA 的 d1+d2 作为共享因子数进行对照，但这不代表两种方法的总表示维数或有效容量相等。每条过程可展开成多个标量 FPCA score。程序分别记录 `lfm_L`、shared/individual score 数及其总和；`subject_latent_dimension` 在 LFM 行中是这一名义 score 总数，不是共同因子数，也不是有效自由度。本实现采用论文可识别性充分条件所蕴含的 `L <= floor((p-1)/2)` 作为候选上界；这个数值约束本身不保证所有可识别性条件。

## 3. 两阶段估计与预测

### 3.1 mFACEs 估计稀疏协方差

只将真正观测到的 `(subject, time, outcome, y)` 传给 R，不传 `Y_full`、真实载荷、真实噪声或原本被遮盖的值。`face` 估计均值，`mfaces` 利用同一受试者的观测乘积估计自协方差和跨结局协方差，用张量积惩罚 B 样条平滑，并对组合的信号协方差做半正定修正。

此阶段复用作者包中的平滑参数选择，而不是另写一个名为 mFACEs 的近似平滑器。每个验证折只执行一次，随后所有候选 L 共用该折的第一阶段结果。

针对当前稀疏设计做了三处局部适配；已安装的 R 包保持原样：

1. 原 `mfaces 0.1-4` 只遍历第一个结局中出现的受试者，漏掉第一结局全缺失但其他结局有观测者。改为遍历所有实际观测受试者的并集。
2. 对某一结局对没有乘积的受试者，剔除相应的零 group size，再交给原 iGCV；不足两个共同受试者的结局对明确报错。
3. 所有结局和结局对使用同一个归一化时间域和样条基。基维数默认最多 10，并按每个结局实际出现的不同时间点数下调，至少需要 4 个时间点。使用足够密的辅助网格计算基的 Gram 矩阵，检查满秩；辅助网格不增加观测。它也避免原代码在不规则观测下为不同结局对选出不同基边界。

`mfaces` 已分离测量噪声；其 `Theta` 是信号协方差在公共正交化样条基下的表示，不会再次减掉噪声。原包将非正噪声估计下限设为 `1e-6` 的行为保留，并在 R diagnostics 中记录警告和受影响结局数。

### 3.2 在该协方差上拟合 LFM 结构

设第一阶段结果在公共正交样条基中为 `Khat_kk'`，第二阶段最小化

\[
\sum_{k,k'}\left\|\widehat K_{kk'}-
\sum_\ell\beta_{k\ell}\beta_{k'\ell}C_\ell-
\mathbf1(k=k')G_k\right\|_F^2,
\quad\beta^\top\beta=I,\quad C_\ell,G_k\succeq0.
\]

这是在统一辅助网格内积下的协方差拟合。C/G 交替作半正定约束的最小二乘更新；beta 用保持列正交的下降更新，每一步检查同一目标函数不增加。初始 beta 来自估计的积分协方差。停止依据为目标函数相对变化及载荷约束梯度，达到迭代上限会记录 `converged=False`。

与原版 FLFM 的具体差别：这里先用 mFACEs 对稀疏协方差做平滑，随后保持该均值和噪声估计，进行上述结构拟合；原版交替更新中还对 C/G 平滑并更新噪声。这里不重复平滑，也不声称两套估计器在完整数据上数值相同，或直接继承原论文的全部理论保证。载荷优化器和初始化也有明确变化。

预测前按默认 PVE 0.95 截断：共享 C 的特征值放在一起选择阈值，各个结局的 G 分别选择。保存截断前及预测用的 C/G，方便后续诊断。

### 3.3 用已观测值预测缺失值

在 Gaussian working model 下，令 O 为某受试者已观测的坐标、M 为要预测的坐标：

\[
\widehat Y_M=\widehat\mu_M+
\widehat K^{LFM}_{MO}
(\widehat K^{LFM}_{OO}+\widehat R_{OO})^{-1}
(Y_O-\widehat\mu_O).
\]

实现用 Cholesky 线性求解；维数适合时使用等价的 Woodbury 形式。整个结局缺失时可以借助其他结局的信息；整个受试者没有观测时返回估计的总体均值。输入支持共同 `(J,)` 或受试者特异 `(n,J)` 的时间矩阵；原有数据生成器及 FDApy 接口本身仍是共同时间网格，不能据此称整条旧 simulation 流程已经支持不规则时间。

## 4. 固定因子数、可选选维与耗时

当前 simulation 的主比较采用显式固定维数：使用 `--lfm_rank L` 指定共享过程数。已取消最初实现中的默认 CV；未指定固定 L 或候选集合时，程序在生成数据/拟合前报错，不会自行决定候选值。具体 scenario 的 L 仍需预先约定，代码不自动设成 HPPCA 的 d1+d2。

- `--lfm_rank 4` 表示固定四条共享过程，不做 L 的 CV；`L=0` 是合法的无共享因子模型。
- **固定 L 指定共同因子数；PVE 指定拟合后预测所保留的时间分量。** 当前将共享 C 的特征值合并后按 PVE（默认 0.95）截断，各个结局的 G 则分别截断。这些数量可随 simulation replicate 变化，不是在重新选择拟合阶段的 L。固定各过程 FPCA rank 可以固定名义 score 数，但仍不能证明有效容量完全相等；若只要求预设共同因子数，无需因此固定全部 U/V 的时间分量。当前代码没有固定各过程 FPCA rank 的参数。
- 只有显式传 `--lfm_ranks L1 L2 ...` 才启用选维（单一候选视为固定 L）。选维模式默认 5-fold 按受试者划分，仅训练受试者参与均值、协方差、平滑参数和载荷估计。
- 在选维模式下，验证受试者原本可见条目再遮盖 20%，用剩余观测预测；每位可评分受试者至少留一个条件观测。按全部验证目标的加权 MSE 选 L，完全相同时选较小值。
- 同一折不同 L 共用同一次 mFACEs 拟合；最后用选定 L 在全部可见数据上拟合一次。固定 L 的模式仅执行最终的这一套拟合。
- `total_time` / `fit_predict_seconds` 包含 R 启动、观测数据交换及拟合/预测；显式启用 CV 时也包含选维成本。另有 covariance、optimization、prediction 和 CV 分项；CV 耗时与前三项重叠，不能全部相加。
- 固定 L 与通过 CV 选 L 的 runtime 应分别报告。指定 L 本身尚未完成 equal-capacity ablation。

## 5. 运行与输出

在仓库根目录安装新增 R 依赖到独立目录，不改 Python 环境：

```bash
Rscript --vanilla simulations/section_3_2_method_comparison/install_lfm_dependencies.R /path/to/local/R/library
```

在已有数据上只追加 LFM；下面的 L=4 仅演示固定参数用法，不表示已确定各 simulation scenario 的 L：

```bash
python simulations/section_3_2_method_comparison/simulate_and_fit_comparison_models.py \
  --dataset_npz /path/to/saved_dataset.npz \
  --savepath /path/to/comparison_results \
  --methods LFM_mFACEs --lfm_rank 4 \
  --lfm_rscript /path/to/Rscript \
  --lfm_r_library /path/to/local/R/library
```

默认方法列表仍为三个原有 comparator；LFM 需要显式选择。也可以设置 `HPPCA_RSCRIPT`、`HPPCA_R_LIBRARY`。不要为新方法另生成同参数的数据：用现有 `--dataset_npz` 可以直接复用 `0_3` 保存的 bundle。仅一个进程写同一个 comparison CSV，避免并发覆盖。

当 `0_3` 的对应 case 还在运行时，LFM 应使用独立的结果 `--savepath`；待汇总时合并各结果目录。已保存的数据可以共享，同一个 CSV 不应由新旧两个任务同时追加。

本地 `code/0_4_submit_lfm_mfaces.sh` 已于 2026-09-29 提交为 **2866657**，通过 `afterany:2792363` 等待 0_3 整批结束。它只运行 LFM，读取 0_3 保存的 IID/RBF、0.1/0.3/0.5 缺失率、两种 panel、seed 1–100 的数据，共 1200 个 task。J=5/d1=d2=2 固定 L=4，J=10/d1=d2=4 固定 L=8，PVE=0.95；这是预设共享因子数的比较，不是已完成的等容量实验。输出进入独立的 `sim_results/lfm_20260928_section3_2/comparison/`，详细日志进入 `sim_log/log_lfm_20260928_section3_2/`。源码、环境检查和提交记录位于结果根目录的 `_submission/`，作业使用冻结的源码。使用 `--list-grid`、`--dry-run TASK_ID`、`--check-inputs` 可以检查而不拟合；缺少数据的任务会退出，不会重新生成数据或重跑旧方法。此次按用户要求直接提交完整 array，p=50 的实际资源用量尚待运行日志确认。

输出包括：

- 原 `compare_metrics_partial_<tag>.csv` 中新增 LFM 一行，保留其他方法的行；包括原有 MSE/MAE、coverage、runtime/memory/status，以及 `lfm_L`、CV MSE、PVE、实际基维数、score 数、迭代/收敛和分阶段耗时。
- `fit_LFM_mFACEs_<tag>.npz`：所有预测、beta、C/G、PVE 截断后的 C/G、score 数、噪声、均值、时间基及目标函数历史。
- `fit_LFM_mFACEs_<tag>_run.json`：完整设置、源代码 hash、Python/R 版本、警告、rank 选择和失败记录。
- `fit_LFM_mFACEs_<tag>_lfm/`：每个 CV 折及最终 mFACEs 的 R log、diagnostics、紧凑 NPZ/RDS；`rank_cv.csv` 和验证受试者/遮盖掩码。未将重复的观测 CSV 永久保存。

匹配源代码、环境、设置且产物齐全的成功结果会直接复用。原方法在未被请求时不会重跑；修改后的 LFM 代码也不会改动 `0_3` 已提交的源代码快照。

汇总 R 脚本保留新方法及失败/不收敛数量，并按选维规则而非最终选到的 L 分组。绘图脚本识别 `LFM_mFACEs`，包含该方法时改用完整纵轴，避免旧断轴隐藏新结果。

## 6. 验证范围

独立检查放在仓库外的 `code/simulation_checks/`：

- `check_lfm_mfaces.py`：协方差收缩与原 FLFM 密集数据乘积公式核对；载荷梯度有限差分；已知 LFM 协方差恢复；不规则坐标下的条件预测与直接高斯矩阵公式核对；CV 掩码的可见性和可复现性。
- `check_mfaces_adapter.R`：完整数据相同基下与未经修改的 mfaces 对照；整条结局缺失和不规则时间下的结局置换检查。完整数据协方差最大差约 `1.7e-12`，两个置换检查相对误差低于 `5e-15`。
- `run_lfm_integration_checks.py`：实际调用 R；依赖缺失明确失败；追加 LFM 不改变已有 PPCA 拟合文件；成功结果不重复拟合；`J=10,p=10` 不规则时间和 70% 缺失，包括全缺失结局/受试者。
- 原有 `check_revision_metrics.py` 四项检查继续通过。

固定 L 和选维的小型 CLI 流程均已跑通。以上是实现正确性与通路检查，不是正式论文结果，也不是与原作者密集 FLFM 整个算法等价的验证。p=50、100-replicate array 已提交并等待上游任务，正式结果和全规模内存/时限尚待验证；p=10/30 实验未包含在此次提交中。

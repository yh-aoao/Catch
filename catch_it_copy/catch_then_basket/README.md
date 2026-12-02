# 连续接球 → 投框测试

使用四任务 Future 学生，先运行原 Throw 接球控制，接球稳定后自动切到 Basket。切换不调用 reset、不重放置球、不更换模型；逐项校验 qpos、qvel、ctrl、act、仿真时间、球质量惯量和几何接触参数完全一致。切换时清空 GRU 和上一动作，并将 Basket 搬运保持姿态设为接球后的实际姿态。

稳定接球默认要求连续 0.3 秒：球接触手部、球相对手部速度不超过 0.3 m/s、球距 link6 不超过 0.18 m。原 Throw 超时 success 不作为稳定接球成功。该检测使用仿真状态，是实验用任务调度器；实机需要用触觉/夹持反馈及视觉速度估计替代。

```bash
conda activate dcmm
cd /home/isee/Catch/catch_it_copy
python -m catch_then_basket.run \
  --checkpoint /home/isee/Catch/11-19/student_last.pth \
  --output /home/isee/Catch/analysis_artifacts/catch_then_basket_viewer_01 \
  --episodes 10 --device cuda:0 --viewer
```

去掉 `--viewer` 使用 EGL；可加 `--egl-device-id 0`。输出目录必须是新目录，避免覆盖记录。默认 CPU，可按机器修改 device。可调 `--hold-seconds`、`--relative-speed`、`--palm-distance`，修改阈值后结果不宜直接对比。

`summary.json` 包含稳定接球率、全流程投框率、接到后投框条件成功率及每回合失败阶段；`episodes.jsonl` 随每回合增量保存。`--check-handoff --episodes 1` 强制切换仅检查接口与物理状态，不代表真实接球成功，不能用于评估成功率。

这是零额外训练的串接基线。Basket 原本从预设托球姿态训练，实际接球姿态和球动力学可能不同；因此独立 Basket 高成功率不保证串接成功。保留原 Throw 球参数，篮筐从场景开始就存在。仅本测试环境关闭 Basket 手指姿态奖励初始化约束（该约束拒绝非预设杯状手势），控制尺度和动作头不变；原训练与评估文件不修改。

## Bridge 学生版本（2026-11-30）

`bridge_run.py` 支持 `visual_bridge_basket_v1`，与上面的旧 Future 脚本独立。
先建立带 0.6m 篮筐的 Throw 场景，保持接触、相对速度≤0.3m/s、距手部≤0.18m 连续0.3秒后切换 Basket 指令。
切换时将当前同一个 `Dcmm`（包含同一 model/data 和控制器）交给原生无辅助 Bridge 环境逻辑，不调用 reset、不移动球、不修改质量或几何。原生 Basket 的逻辑状态在回合开始前准备，切换时只重启任务计时、同步控制目标并清空 GRU/上一动作。
球保留 Throw 的形状和随机参数，并非替换成 Basket 训练网球；这也是零样本串联的分布差异。当前串联版本限定 sphere，避免将非球体的尺寸直接用于原生 Basket 球形命中判定；每次环境创建时随机物理参数，和现有 Throw 工厂的采样方式一致。
成功使用 `basket_region_hit`，与独立 Basket 命中标准相同。稳定接球调度器使用仿真接触与速度信息，不会向学生网络额外输入这些信息。

```bash
cd /home/isee/Catch/catch_it_copy
python -m catch_then_basket.bridge_run \
  --checkpoint /home/isee/Catch/11-30/student_best.pth \
  --output /home/isee/Catch/analysis_artifacts/bridge_chain_viewer \
  --episodes 20 --object sphere --device cpu --viewer
```

去掉 `--viewer` 使用 EGL，可添加 `--egl-device-id 0`。输出目录要求不存在；每回合写入 `episodes.jsonl` 和 `summary.json`。`--check-handoff` 只做强制切换及一次零动作的接口校验，不能计算成功率。

### 接球段对照

`--catch-only` 在稳定接住后结束，不切换 Basket。可叠加 `--hide-basket` 将篮筐子树几何设为不可见且无碰撞，用于区分新增篮筐场景的影响；这不是原始 Throw 工厂的完全等价替代。
两组使用相同 `--seed`、目标和回合数，逐回合显式重播 NumPy/Python 重置种子；`reset_state_sha256` 可检查初始物理状态是否一致（该哈希不包含可见性和碰撞掩码）。统计额外保留手部接触、最长稳定持球时长、接触物体的 body 名称。
本次补丁调整了回合重置播种顺序，新的对照应在新目录重新运行，不与旧 `chain_eval100` 逐回合直接配对。

### 接住后才显示篮筐

完整串联添加 `--basket-after-catch`：Catch 阶段关闭篮筐渲染和碰撞；稳定接球后、第一帧 Basket 视觉采集之前恢复原始 RGBA 和碰撞掩码，同时切换任务指令。下一回合重新隐藏。篮筐位置在回合开始时采样，切换时不移动篮筐、球或机器人，不推进仿真。物理状态哈希校验仍开启，显示/碰撞掩码是有意切换的场景属性，不在该哈希中。
这用于定位并绕开新增场景对现有接球策略的影响，是阶段化仿真实验；不能代表实机中篮筐始终存在时的完整能力。不能与 `--catch-only` 或 `--hide-basket` 同用。未执行该新选项的实际模型测试。

### Bounce → Basket

新增 `--catch-motion bounce --object tennis_ball --basket-after-catch`。Bounce 使用 checkpoint 中的原生 object_benchmark/physical_v2/controlled_hold_v1 工厂及 Bounce 动作尺度（手指尺度与 Throw 不同），而非将 Throw 初速度改成弹跳。
Bounce 目标固定且仅限 tennis_ball；其他目标参数会报错，环境强制 fixed 模式，不做目标类别混合采样。接球时篮筐隐藏且无碰撞；同一稳定持球调度器触发 Basket。原生 Bounce 的成功终止若先满足其0.35m/s阈值，则仅延后成功终止，继续等待串联使用的0.30m/s、持续0.3秒条件；不延后碰撞、越界等失败。
篮筐固定体在首次 reset 前加入 Bounce 模型，切换时不替换 model/data、不 reset 球。切换后保留 Bounce 的细物理时间步，将 Basket 的物理步数设为策略周期/物理时间步，保持40ms策略周期。Basket PID 在细步上更新，与原生 Basket 的2ms控制器采样不同，这是该串联实验的数值控制差异；原训练代码不修改。
球的材料、质量、惯量、碰撞球半径在切换时保持；YCB 可视网格半径不会被误用为碰撞半径。只执行语法检查，尚未运行该 Bounce 串联的实际模型测试。

```bash
python -m catch_then_basket.bridge_run \
  --checkpoint /home/isee/Catch/11-30/student_best.pth \
  --output /home/isee/Catch/11-30/bounce_chain_viewer \
  --catch-motion bounce --object tennis_ball --basket-after-catch \
  --episodes 20 --seed 20261130 --device cuda:0 --viewer
```

Bounce 切换控制器修复：BounceGrasp 的 BoundedHandPID 无普通 PID 的 e_prev/init，直接调用 Basket._reset_targets 会报错。串联在 Bounce→Basket 时复制本回合原生 Basket 的手指 PID（包含其增益与限幅），只更换控制器对象，不改变关节/球物理状态；回合结束恢复 Bounce 的控制器。交接记录包含两侧控制器类型。失败后重试请使用新输出目录，不覆盖旧记录。

### Throw → Basket：仅网球（当前入口）

当前 bridge_run 的 Throw 和 Bounce 都限定 `--object tennis_ball`，不再接受 sphere 或其他类别。Throw 沿用原 Throw 发射与接球控制，物体替换为 YCB 网球的可视网格、解析碰撞球、固定资产质量和惯量；关闭原五形状/质量随机化。网球碰撞代理的接触统一映射回 object 标记，确保接球检测和 Basket 释放检测一致。切换时不重新生成/替换球，不改变球的物理参数。

```bash
python -m catch_then_basket.bridge_run \
  --checkpoint /home/isee/Catch/11-30/student_best.pth \
  --output /home/isee/Catch/11-30/throw_tennis_chain_viewer \
  --catch-motion throw --object tennis_ball --basket-after-catch \
  --episodes 20 --seed 20261130 --device cuda:0 --viewer
```

历史章节中的 `--object sphere` 是旧版本实验命令，当前版本会拒绝。此修改只做语法检查，实际测试由用户执行。

### 任意位置主动抛出（独立测试模式）

添加 `--release-anywhere`。只用于真实 Catch→Release，不可与 --catch-only/--check-handoff 同用。绕过 Bridge 的到位阶段与提前释放终止逻辑，使用原生自主控制的20维动作，替换本实例的飞行判定为独立释放判定。不提供停车、抛球动作或物体外力辅助。保留实际碰撞、落地、超时失败；不要求命中或停稳。学生输入与权重不变，仍会看到接住后显示的篮筐。

有效释放要求：最后一次手接触时球的世界水平速度≥0.8m/s、相对手部水平速度≥0.5m/s；连续无手接触≥0.1秒；球手距离比释放前增加≥0.05m；球位移≥0.05m；球手几何间隙≥0.01m；释放观察期间无非手部碰撞。可用 --release-min-speed/--release-gap 调整前两项中的世界速度、无接触时间。该指标是操作性定义，不能仅凭速度排除所有非主动释放，轨迹仍需人工抽查。

summary.json 的 active_releases / active_release_rate / active_release_given_catch 分别为主动释放次数、占全部回合的比例、接住后的条件释放比例；每回合 release_anywhere_details 记录速度、间隙和时刻。旧 purposeful_launch、ready、hit 指标在此模式不用于评价，不能与原成功率直接比较。达到新释放标准即可结束回合，不等待命中。

例如原命令加入 --release-anywhere，并换新输出目录；Throw/Bounce 均仅使用网球。修改完成后执行7项纯指标测试和语法检查，未运行实际仿真/模型测试。

### 延长接球后的观察时间

`--basket-seconds 60` 将接球切换后的任务观察上限设为60秒；不设置则继承checkpoint原上限。该参数同时进入 Basket options 与原生环境初始化，总步数预算由接球时限、Basket时限和实际策略周期自动计算，不再固定为700步。接球阶段时限不延长，落地/碰撞等真实失败仍立即结束。summary记录basket_seconds，每回合记录basket_elapsed_seconds，handoff记录sim_time，便于区分15秒内与之后完成的释放。未运行实际模型测试。

### 同一接球状态：学生 vs Basket 教师

新增 `python -m catch_then_basket.compare`。使用相同学生、同一接球种子和网球参数重放三条分支：student（现有学生）、teacher-auto（教师原始阶段/动作头路由）、teacher-throw（诊断性强制使用教师投球头）。所有分支在 Catch 时仍由同一学生接球，接住后才显示篮筐，采用 release-anywhere 的独立释放标准。

为避免 release-anywhere 绕过 Bridge.step 后教师永远留在 carry_head，配对模式会在所有分支中单独运行原生 ready_to_throw 检测、更新教师任务位；不恢复提前释放失败。teacher-throw 只在教师输入中将任务位设为投球，不改机器人、球、目标位置或控制增益。学生网络没有获得额外阶段输入。

这是确定性重放并校验分支起点的对照，不是把球搬到近似姿态：交接 SHA256 包含 mjSTATE_INTEGRATION、模型/球物理参数、目标、PID内部状态、控制目标、延迟队列、历史观测和物理RNG。只有所有分支稳定接住且交接哈希完全一致的回合进入配对结果。哈希不一致会列出，不得当作模型失败或配对样本。

teacher必须与学生配置中的教师SHA256一致。本地 `backups/bridge_candidate_20261126/teacher_last.pth` 经只读哈希核对，为 e00e4fb57fdd3db35e2e8944f008f9d53a5925c18789549b603f56890805c552，与当前学生一致。教师读取真实球/篮筐状态，学生读取视觉，因此教师优势还包含观测差异；不能只由配对结果断言姿态或蒸馏是唯一原因。

```bash
python -m catch_then_basket.compare \
  --checkpoint /home/isee/Catch/11-30/student_best.pth \
  --teacher-checkpoint /home/isee/Catch/catch_it_copy/backups/bridge_candidate_20261126/teacher_last.pth \
  --output /home/isee/Catch/11-30/throw_teacher_student_compare \
  --catch-motion throw --episodes 20 --basket-seconds 60 \
  --seed 20261130 --device cuda:0 --egl-device-id 0
```

三条分支依次运行；每条分支的日志和summary保存在子目录。总汇总 comparison.json 包含 matched_catches、active_releases、active_release_given_matched_catch、student_teacher_matrix 和未匹配回合。可用 --viewer 观察；--summarize-only --output 目录 仅重做汇总。需新输出目录。只执行语法检查与11项纯指标/配对逻辑测试，未运行实际模型对照。


### Roll → Basket with table removal
`bridge_run --catch-motion roll --object tennis_ball --basket-after-catch
--release-anywhere` uses the checkpoint native Roll environment. Require the shared
0.3-second stable hand hold and no object/table contact throughout that interval.
At handoff hide all table-body geometry and disable its collision, then reveal
the hoop. Preserve robot/ball state, mass, friction, model and data. Restore the
table at the next episode. This is a scene-removal diagnostic, not a real-world
robot maneuver. Per-episode `handoff.table_removed` records the intervention.
Actual simulator validation is to be run by the user.

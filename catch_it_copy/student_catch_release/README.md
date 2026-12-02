# 从当前学生实际接球状态专项微调释放

目标：继续训练 `11-30/student_best.pth` 的 Basket 动作头。当前学生实际接球，接住后恢复篮筐；不重置/移动球；保持实际交接状态，由同一 Basket 教师的投球分支示范调整和释放。学生仍只输入两路深度、36维自身状态、上一执行动作和Catch/Basket指令；教师的球状态、目标状态与阶段位不作为学生输入。

初版冻结视觉编码器、GRU、Catch动作头、Future/辅助头和归一化，只更新 Basket head。保存时逐张量检查其他权重/缓冲完全不变。因此相同输入和历史下 Catch 输出函数保持，但原独立 Basket 行为可能改变，且不能保证闭环释放率必然提高。

## 1. 采集（实际运行由用户执行）

```bash
conda activate dcmm
cd /home/isee/Catch/catch_it_copy
python -m student_catch_release.collect \
  --checkpoint /home/isee/Catch/11-30/student_best.pth \
  --teacher-checkpoint /home/isee/Catch/catch_it_copy/backups/bridge_candidate_20261126/teacher_last.pth \
  --output /home/isee/Catch/11-30/catch_release_data_v1 \
  --catch-motion throw --rollin teacher \
  --attempts 300 --num-workers 4 --basket-seconds 10 \
  --seed 20261201 --device cuda:0 --egl-device-id 0
```

attempts是接球尝试总回合，并非保证成功示范数。4个采集进程同时运行，各自真实接球并输出 `shard_XX/collect.log`、`run/summary.json`、成功轨迹 `demos/demo_*.npz`。默认不保存教师失败轨迹。教师必须与学生原教师SHA256匹配；上述本地备份哈希一致。

完整Basket序列从交接后的第一帧、GRU零状态/上一动作零开始，保存两路固定归一化深度（float16）、自身状态、上一实际执行动作、教师20维标签和仿真时间。教师依据当前实际状态标注，接球后没有重放置球或环境持球辅助。只收集网球，沿用独立的任意位置主动释放指标，无停车和命中要求。10秒是首轮示范采集上限，原教师投球分支多数成功在1秒左右；可增加 --basket-seconds。

## 2. 从当前 checkpoint 专项训练

```bash
python -m student_catch_release.train \
  --init-checkpoint /home/isee/Catch/11-30/student_best.pth \
  --datasets /home/isee/Catch/11-30/catch_release_data_v1 \
  --output /home/isee/Catch/11-30/catch_release_head_v1 \
  --device cuda:0 --updates 3000 --learning-rate 0.0001 \
  --eval-every 100 --save-every 500
```

这是3000次动作头更新，不是重新从零运行四任务蒸馏。训练不运行仿真/教师、不渲染深度；先以冻结原模型从头顺序编码完整Basket序列，分块传递GRU隐藏态，再使用缓存的256维特征训练动作头。训练目标为三组动作（底盘/臂/手指）等权软动作BCE+MSE，释放前0.2秒到后0.1秒权重3倍，按每条轨迹归一化；有很小的初始参数锚定惩罚。每次均匀抽取轨迹和帧，避免长序列淹没短成功轨迹。

按交接状态哈希划分训练/留出集，同一起点重复采集不会跨集合泄漏。至少需要两个不同成功接球状态。`dataset_manifest.json` 保存数据哈希、分组及划分。

输出 student_last.pth / student_best.pth（保留原Bridge学生schema，可被现有评估入口加载）、每500次 student_XXXXXX.pth，以及专用 resume_last.pth。`student_best`按留出轨迹动作MSE选择，不是按仿真成功率选择。原 iteration 保留为源蒸馏轮数，专项更新次数另存 specialization.update，避免把头部更新误报为完整蒸馏轮数。原checkpoint文件不覆盖。

继续此专项训练用同一命令添加 `--resume 输出目录/resume_last.pth`，保持数据、初始checkpoint、损失和采样设置一致，可增大 --updates；不要用四任务 run train 读取这个专用resume。

## 3. 闭环验证（模型行为必须另测）

```bash
python -m catch_then_basket.bridge_run \
  --checkpoint /home/isee/Catch/11-30/catch_release_head_v1/student_best.pth \
  --output /home/isee/Catch/11-30/catch_release_head_v1_eval \
  --catch-motion throw --object tennis_ball --basket-after-catch \
  --release-anywhere --basket-seconds 60 \
  --episodes 100 --seed 20311130 --device cuda:0 --egl-device-id 0
```

初始模型和专项模型都要使用相同评估种子、时间和判定，不可用训练动作误差代替闭环成功率。viewer可加 --viewer。新的评估种子不应使用采集种子。

## 4. 需要时补学生自己的误差状态（DAgger）

第一轮成功示范可能存在教师执行与学生执行的分布差异。用专项后的 checkpoint 再 collect，添加 `--rollin student --keep-failed-student-labels`，改用新输出目录。该模式由学生执行每一步，教师投球分支只为学生实际遇到的状态提供纠正标签；失败轨迹标签不保证教师在该状态能恢复，应作为后续实验单独评估。

再训练时 `--datasets 第一轮目录 第二轮目录 --include-student-failures`，使用新输出目录、以第一轮 student_best.pth 为 init-checkpoint。仍只更新Basket head。不要将教师失败轨迹混入成功示范。后续若动作头专项训练不足，再考虑有原任务回放保护的共享GRU微调；本版本未解冻共享模块。

仅完成语法与纯数据/指标/分组测试；未执行真实采集、模型训练、模型推理或仿真。

## Full native Basket teacher (carry/navigation + throw)

Collection now defaults to `--teacher-mode auto` and a 60-second Basket limit.
It executes the complete native Bridge teacher/environment, including readiness
routing and premature-release failures. No `release-anywhere` override is used.
Labels use the SAME phase routing as the executing teacher; the student still
receives only vision/proprioception/previous action/Basket task instruction.
Keep entire successful hoop-hit episodes, including movement, not just release
frames. Phase metadata balances total carry and throw frame weight in training.
It supervises the existing single Basket action head; no new student heads.
Failed teacher attempts remain in summaries but are excluded from demonstrations.
If zero hit demonstrations are collected, stop and diagnose teacher performance
from real catches; never silently replace with forced-throw data. Dataset modes
cannot be mixed within one specialization run. `--teacher-mode throw` explicitly
selects the previous release-anywhere forced-throw collection behavior.
Use a NEW dataset/output directory when switching modes. This collection changes
the default, so old scripts that require forced throw must pass it explicitly.

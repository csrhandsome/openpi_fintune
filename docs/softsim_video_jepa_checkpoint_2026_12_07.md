# SoftSim 纯视频 JEPA 的第 20 个 epoch checkpoint

以 5090 上 `epoch_0020.pt` 内嵌的 `config`、`model_config` 和 `step` 为准。数据量来自同目录的 `data_summary.json`，最终验证值来自 `metrics.jsonl`。

| 项目 | 值 |
| --- | --- |
| 机器与仓库 | 5090，`/home/sustechdl/three/openpi-force` |
| 实验目录 | `checkpoints/force_encoder/jepa_video16_tube2_ema_soft_sim_packed_5090_20epochs_20261204/` |
| 固定 checkpoint | `epoch_0020.pt` |
| 保存时间 | 2026-12-07 00:01:31（北京时间） |
| 保存步数 | 1,430,140，完成 20 个 epoch |
| SwanLab | [9owcbev2](https://swanlab.cn/@csrhandsome/openpi/runs/9owcbev2/chart) |

## 架构与目标

| 项目 | 设置 |
| --- | --- |
| 样本 | 每个样本来自单个手指相机，16 帧 RGB，分辨率 224×224。四个指内相机都参与训练 |
| Patch embedding | Conv3d，卷积核和步长均为 `(2, 16, 16)`。Student 与 EMA teacher 卷积权重形状均为 `[768, 3, 2, 16, 16]` |
| 时空 token | 每个 clip 有 `8 × 14 × 14 = 1,568` 个 token |
| 编码器 | ViT-Base，12 层、12 个注意力头、768 维，MLP ratio 4 |
| Predictor | 4 层，768 维 |
| 掩码 | 2 个局部矩形和 2 个全局矩形沿时间展开。局部面积比例 0.05–0.10，全局 0.15–0.20，目标区域最大重叠 0.25 |
| 训练目标 | 用掩码 Student 的可见上下文预测完整视频 EMA teacher 的归一化目标特征，计算 masked MSE |
| 最终验证 | `val/prediction_loss = 0.08810`（1,430,140 步） |

该 run 使用纯自监督 EMA 目标，`val/loss` 等于 `val/prediction_loss`。FEM 标签和 SIGReg 均未参与目标计算。

## 数据与训练

- 使用 SoftSim packed LeRobot v3 的 42 个任务。训练集有 3,484 条轨迹、572,056 个单相机 clip，验证集有 195 条轨迹、32,104 个 clip。按 episode 切分，配置的验证及测试比例各为 5%，seed 为 42。
- clip 起点间隔为 5 个原始帧，clip 内每隔 2 个原始帧采样，16 帧覆盖 31 个原始帧位置。视频按 frame index 读取。
- BF16，batch size 8，4 个 data loader worker。每个 epoch 打乱并遍历训练 clip，共 71,507 步。每 1,000 步验证一次，每次 20 个 batch，每 5 个 epoch 保存一次。
- AdamW，学习率在前 2,000 步升到 `3e-4`，之后按余弦降到 `1e-6`。Weight decay 从 0.04 升至 0.10，EMA momentum 从 0.996 升至 1.0，全局梯度裁剪阈值为 1.0。

## 用于双指 FEM 实验

这份 checkpoint 可以作为双指视频模型的编码器初始化。两者的时空 patch embedding 形状相同。复用时可将 `target_encoder.*` 的 EMA 权重同时载入新模型的在线编码器和 EMA teacher，分别初始化双指 predictor、FEM 回归头和优化器。新实验评估前，按原始轨迹身份核对 packed 预训练的 train split 与 FEM 的验证及测试 split。

## 为什么 FEM 分支需要池化

对每只手指，16 帧触觉图像对应 8 个时间位置，每个位置有 196 个空间 token，每个 token 为 768 维。完整时空特征可写成 `[B, 8, 196, 768]`。

**纯视频 JEPA 的目标也有时空位置。** EMA teacher 编码完整片段，为每个位置产生一个 768 维目标。Student 只编码可见 token，predictor 按遮挡位置输出特征。训练把每个遮挡位置的预测和 teacher 在同一位置的目标配对算 MSE，形状是 `[B, N_masked, 768]` 对 `[B, N_masked, 768]`。时空维度在预测过程中保留，编码器导出整段向量时才可以选择全局平均。

**FEM 标签为每根手指在每个采样时刻提供一个 11 维向量。** 例如，三轴合力来自自由网格节点的等效外力求和，另外还有力矩、弹性能、最大位移、最大应力等。标签没有与图像 patch 对应的空间格子，回归头需要先把同一时刻的空间 token 聚合成每指一个向量。

| FEM 分支 | 每指特征形状 | 双指预测与标签对齐 |
| --- | --- | --- |
| 旧版整段平均池化 | `mean(dim=(1, 2))`，从 `[B, 8, 196, 768]` 到 `[B, 768]` | 输出 `[B, 2, 11]`，对齐片段末帧 |
| 逐 tubelet 空间池化 | 每个时间位置独立对 196 个 token 做均值或注意力池化，从 `[B, 8, 196, 768]` 到 `[B, 8, 768]` | 共享回归头输出 `[B, 8, 2, 11]`，逐位置对齐各 tubelet 的末帧。末帧监督实验只在最后一个位置计算 FEM loss |

旧版把各时刻的特征平均后再预测末帧，回归头失去了直接读取末端时间位置的路径，容易稀释只在末段出现的形变。逐 tubelet 池化保留了时间索引。由于视频 Transformer 的注意力跨时间，每个位置的输出仍可包含其他帧提供的上下文。

训练主线配置和三组权重的测评协议见 [SoftSim 双指视触觉 benchmark](softsim_fem_benchmark.md)。

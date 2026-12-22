# SoftSim 双指视触觉 benchmark

从 5090 的项目根目录运行，传入 benchmark 所在代码目录的 `PYTHONPATH`。

```bash
PYTHONPATH=src .venv/bin/python -m force_encoder.softsim_benchmark \
  --output outputs/force_encoder/softsim_benchmark/report.json
```

默认比较纯视频 `epoch_0020.pt`、末帧监督和逐 tubelet 监督，读取各 checkpoint 的冻结 EMA 编码器。`--candidate PATH` 可以把新权重加入同一份报告。报告保留模型路径、随机种子、样本索引和每个切片的有效样本数。

| 测试 | 协议 |
| --- | --- |
| 表征健康度 | 640 个验证 clip 上对双指全局向量算 RankMe，对同一 tubelet 内不同空间 token 算平均余弦相似度 |
| 冻结力学探针 | 从末 tubelet 的空间特征通过注意力池化预测每指三轴力和力矩。固定训练池默认 1,024 个 clip，三个嵌套档位用 10、102、1,024 个 clip。额外报告法向力变化最大的前 15% 样本，以及法向力变化处于下半区、切向幅值变化处于上四分位的样本 |
| 几何与接触 | 回归首末触觉图像差分的质心，单位为 224×224 图像上的像素。用 `abs(Fz)` 的 0.05–0.30 N 样本和低于 0.05 N 样本做轻触二分类，报告 balanced accuracy |
| 原 predictor 兼容性 | 移除倒数第 2 个完整 tubelet 后，把各冻结编码器的上下文 token 送入纯视频 `epoch_0020.pt` 的 predictor。保留末 tubelet 作为上下文，目标统一取纯视频 EMA 的对应 token。该 MSE 衡量接入原 predictor 后重建旧特征的误差 |
| 上下文动作探针 | 双指冻结特征加末帧本体状态，2 层 MLP 预测同一轨迹的下一帧 action。通过任务、episode、帧号从 packed 版对齐状态与动作，报告原始和归一化 MSE |

速度版的 100% 指固定训练池的 100%。完整训练集有 286,028 个双指 clip，比例和实际样本数都写入 JSON。几何读出使用图像变化质心代理，SoftSim 节点未经过相机投影标定。动作读出是离线代理指标。

## 首轮对比

默认三组在 5090 上完成用时 85 秒。

| 指标 | 纯视频 | 末帧监督 | 逐 tubelet |
| --- | ---: | ---: | ---: |
| RankMe | 46.11 | 38.97 | 34.20 |
| 空间 token 余弦 | 0.414 | 0.557 | 0.509 |
| 10% 探针三轴力 MAE（N） | 0.791 | 0.572 | 0.566 |
| 图像变化质心误差（px） | 17.25 | 16.79 | 16.64 |
| 轻触 balanced accuracy | 0.746 | 0.775 | 0.756 |
| 固定 predictor 时序 MSE | 0.121 | 0.547 | 0.542 |
| 下一步动作归一化 MSE | 0.02477 | 0.02556 | 0.02445 |

纯视频 JEPA 训练保留时空位置，在遮挡位置逐 token 比较预测与 EMA 目标。导出整段特征时的全局均值属于读出操作。逐 tubelet 监督后，冻结力探针的误差降低，RankMe 也下降。当前质心代理误差同样降低，因此空间 token 相似度与全局秩需要和具体几何读出一起解释。时序 predictor 取自纯视频基线，因此该项衡量其他权重对原空间的兼容性。

## 仅用过去帧的线性时序探针

下面的入口沿用固定训练和验证样本。每组冻结 EMA 编码器只把前 7 个 tubelet 送入 attention，用倒数第 2 个 tubelet 的空间均值训练独立的岭回归。目标有两个，分别是同一编码器看到完整片段时末 tubelet 的空间均值，以及从倒数第 2 个到最后一个 tubelet 的每指有符号法向力变化。

latent MSE 除以同一组预测训练集均值的 MSE，数值越低表示线性头解释了更多验证变化。报告也包含直接沿用上一 tubelet 表征的误差。法向力变化使用各组共享的物理标签和牛顿单位，并与预测零变化对照。

```bash
run=checkpoints/force_encoder/softsim_video_jepa_fem_tubelet_attention_swanlab
PYTHONPATH=src .venv/bin/python -m force_encoder.softsim_temporal_probe \
  --candidate latest "$run/latest.pt" --candidate best "$run/best.pt" \
  --output outputs/force_encoder/softsim_benchmark/at4qbtos/temporal_probe/report.json
```

## 全训练集 1 epoch 的 predictor 对照

从 5090 的项目根目录启动。

```bash
PYTHONPATH=src .venv/bin/python -m force_encoder.softsim_predictor_benchmark
```

默认冻结纯视频 `epoch_0020.pt` 和逐 tubelet FEM 的 `latest.pt`。每组从同一份初始参数分别训练两层 MLP，完整遍历 SoftSim 训练集 1 次，以相同的顺序处理所有 286,028 条双指 clip。两个预测任务分别使用独立的头，目标是该编码器的末 tubelet latent 和两末段之间的每指有符号法向力变化。预测输入只使用末段之前的图像。末段 latent MSE 和法向力变化 MAE 都在同一批 640 条留出片段上计算。

默认输出目录是 `outputs/force_encoder/softsim_benchmark/at4qbtos/predictor_one_epoch/`。启动同一条命令可以从该目录已保存的 predictor 权重、优化器和数据位置续跑。完整遍历和验证后写入 `report.json`。

## 训练主线

正式训练 YAML 默认使用 `tracking_backend: swanlab` 和 `swanlab_metrics_only: true`，从第一条训练记录开始追踪。输出目录的 `swanlab_id.txt` 记录 run ID，可在 SwanLab `openpi` 项目里打开相应曲线。

训练 checkpoint 可以通过同一个入口评估。

```bash
PYTHONPATH=src .venv/bin/python -m force_encoder.softsim_benchmark \
  --candidate checkpoints/force_encoder/softsim_video_jepa_fem_tubelet_attention_swanlab/latest.pt \
  --output outputs/force_encoder/softsim_benchmark/candidate_report.json
```

使用 `config/train/encoder/force_encoder_softsim_tubelet_fem.yaml` 从纯视频 `epoch_0020.pt` 初始化双指 Student 和 EMA teacher，回归头、双指 predictor 和优化器重新初始化。YAML 中的 `model.fem_pooling` 控制空间均值或可学习注意力，`model.fem_supervision` 控制末帧或全部 tubelet，`training.fem_warmup_steps` 控制权重预热，`training.fem_encoder_grad_ratio` 控制加权 FEM 梯度在编码器末层 LayerNorm 上相对 JEPA 梯度的范数比。默认上限为 0.5，设为 `null` 可关闭。

Legacy 为 5090 上的整段时空平均池化加末帧 FEM，SwanLab run 为 `afsac41m`。该训练在约 206,800 步退出，保留了 178,770 步的 `epoch_0005.pt`，其权重保留用于历史复查。

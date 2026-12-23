# ACMMM 医学图像分割项目使用教程

本项目支持 2D / 3D 医学图像分割模型的训练、验证、测试、可视化以及指定 case 的批量推断。

## 1. 环境与目录

### Python 环境

```bash
cd /mnt/f/ACMMM/codes
conda activate ACMMM-temp
```

或直接使用环境中的 Python：

```bash
/home/wangwenyuan/miniconda3/envs/ACMMM-temp/bin/python
```

### 主要文件说明

```text
codes/
├── admin.py                    # 训练 / 验证 / 测试 / 可视化入口
├── infer.py                    # 指定 case 推断入口
├── collector.py                # 组装模型、数据、优化器、评估器、Trainer
├── config/
│   ├── train_config.yaml       # 主配置文件
│   ├── model.yaml              # 各模型参数配置
│   └── dataset/
│       ├── BTCV.yaml           # BTCV 数据集配置
│       ├── BraTS2021.yaml      # BraTS2021 数据集配置
│       └── split/              # 数据划分与增强配置
├── dataloader/                 # 数据集与数据增强
├── models/                     # 分割模型及模型注册表
├── utils/
│   ├── trainer.py              # 训练、验证、checkpoint、日志与可视化
│   ├── tester.py               # 测试
│   ├── evaluator.py            # Dice / IoU / HD95 / ASD 指标
│   ├── optimizer.py            # 优化器与学习率调度器工厂
│   └── visualizer.py           # 2D / 3D 可视化
├── datasets/processed/         # 处理后的数据
├── weights/                    # 默认模型保存目录
└── predictions/                # 默认推断输出目录
```

## 2. 配置文件说明

主配置文件为 `config/train_config.yaml`。

```yaml
BASE_WORKSPACE: /mnt/f/ACMMM/codes

MODEL: unet                  # 模型名称，需存在于 config/model.yaml
MODE: train                  # train / test / validation / visualize
TASK: segmentation
DATA_FORMAT: 3D              # 3D 表示按 case 评估，2D 表示按单张图像评估

EPOCH:
  TOTAL_EPOCHS: 300
  SAVE_FREQ: 50              # 每 50 个 epoch 保存一次 checkpoint
  EVAL_FREQ: 1               # 每 1 个 epoch 验证一次

MODEL_CONFIG: 'config/model.yaml'

DATASET:
  NAME: BTCV
  CONFIG: 'config/dataset/BTCV.yaml'
  AUGMENT: 'config/dataset/split/BTCV/augment.yaml'
  ROOT: 'datasets/processed/BTCV_CT'
  TRAIN_BATCH_SIZE: 8
  EVAL_BATCH_SIZE: 16
  NUM_WORKERS: 4

LOSS:
  W_DICE: 0.5
  W_CE: 1.0
  GT_HAVE_CHANNEL: False

OPTIMIZER:
  NAME: adamw
  PARAMS:
    lr: 0.0001
    weight_decay: 0.0001

LR_SCHEDULER:
  NAME: cosineannealinglr
  PARAMS:
    T_max: 300
    eta_min: 0.000001

EVALUATION:
  INCLUDE_BACKGROUND: False
  METRICS: [Dice, IoU]       # 支持 Dice / IoU / HD95 / ASD

SAVE_DIR: 'weights'
RESUME: null                 # 恢复训练的 checkpoint 路径
```

### 常用配置修改

切换模型：

```yaml
MODEL: unet
```

可选模型包括 `unet`、`attentionunet`、`cdformer`、`mobileuvit`、`mobileuvit_l`、`resukan`、`swinunet`、`transattunet`、`ukan`、`unext`、`wcenet`、`fbampsm`、`freqconvmamba`，具体参数见 `config/model.yaml`。

切换数据集：

```yaml
DATASET:
  NAME: BraTS2021
  CONFIG: 'config/dataset/BraTS2021.yaml'
  AUGMENT: 'config/dataset/split/BraTS2021/augment.yaml'
  ROOT: 'datasets/processed/BraTS2021_MRI'
```

切换损失权重、优化器、学习率调度器和评估指标，直接修改对应的 `LOSS`、`OPTIMIZER`、`LR_SCHEDULER`、`EVALUATION` 字段即可。

## 3. 训练

```bash
cd /mnt/f/ACMMM/codes
/home/wangwenyuan/miniconda3/envs/ACMMM-temp/bin/python admin.py \
  --config config/train_config.yaml \
  --mode train
```

也可以启用环境后直接运行：

```bash
conda activate ACMMM-temp
python admin.py --config config/train_config.yaml --mode train
```

### 命令行参数

```bash
python admin.py \
  --config config/train_config.yaml \
  --mode train \
  --model unet \
  --resume weights/epoch_50.pth
```

- `--config, -c`：配置文件路径，默认 `config/train_config.yaml`
- `--mode`：覆盖配置中的 `MODE`，可选 `train` / `test` / `validation` / `visualize`
- `--model`：覆盖配置中的 `MODEL`
- `--resume`：覆盖配置中的 `RESUME`，用于恢复训练或指定测试权重
  例如 BTCV + unet 的 checkpoint 路径为 `weights/BTCV/unet/checkpoint_50/model.pth`、`weights/BTCV/unet/best.pth`

### 训练输出

训练过程中会在 `SAVE_DIR/{dataset_name}/{model_name}/` 下生成：

```text
weights/
└── BTCV/
    └── unet/
        ├── best.pth                   # 当前验证集指标最好的模型
        ├── logs.json
        ├── checkpoint_50/
        │   ├── model.pth
        │   └── visualize/
        │       ├── epoch_50_case_0.png
        │       └── 2Dslider/
        │           ├── epoch_50_case_0_slice_000.png
        │           └── ...
        └── checkpoint_100/
            ├── model.pth
            └── visualize/
                └── ...
```

每个 checkpoint 包含：

- `model_name`
- `epoch`
- `model_state_dict`
- `optimizer_state_dict`
- `lr_scheduler_state_dict`
- `history`

训练结束后会保存 `logs.json`，内容为训练 loss、验证 loss、各评估指标的历史记录以及 `best_metrics`。当验证集主指标（默认优先使用 `Dice_avg`）取得提升时，会同步更新 `best_metrics` 并保存 `best.pth`。

### 保存时的自动可视化

每次触发常规保存（按 `EPOCH.SAVE_FREQ`）时，会自动使用验证集第一个 case 做可视化：

- `3D` 数据：使用 PyVista 保存 3D 效果图，并把包含 GT 的 2D 切片逐张保存到同级 `2Dslider/` 目录。
- `2D` 数据：保存到对应 `checkpoint_{n}/visualize/2Dslider/` 目录。

所有可视化文件均为 `.png` 格式。

## 4. 验证与测试

### 测试

```bash
python admin.py \
  --config config/train_config.yaml \
  --mode test \
  --resume weights/epoch_300.pth
```

### 验证

```bash
python admin.py \
  --config config/train_config.yaml \
  --mode validation \
  --resume weights/epoch_300.pth
```

测试和验证会打印每个类别以及平均的 Dice、IoU 等指标报告。

## 5. 可视化模式

可在配置中设置 `VISUALIZE` 字段，或通过命令行运行：

```yaml
VISUALIZE:
  MODE: 'validation'         # 使用的数据划分
  CHECKPOINT: null           # 指定可视化权重，未设置时使用 RESUME
  DIM: '2d'                  # 2d 或 3d
  SHOW: true                 # 是否弹窗显示
  SAVE_PATH: null            # 指定保存路径
  AXIS: -1
```

运行：

```bash
python admin.py \
  --config config/train_config.yaml \
  --mode visualize \
  --resume weights/epoch_300.pth
```

无界面环境下建议设置：

```yaml
VISUALIZE:
  SHOW: false
  SAVE_PATH: 'predictions/visualize_demo.png'
```

## 6. 指定 case 推断

推断脚本为 `infer.py`，复用 `collector` 创建模型、评估器和验证模式 DataLoader，默认使用验证数据模式。

### 指定多个 case

```bash
python infer.py \
  --config config/train_config.yaml \
  --checkpoint weights/epoch_300.pth \
  --cases img0035 img0036 img0037 \
  --output-dir predictions
```

### 通过 split 文件指定 case

```bash
python infer.py \
  --config config/train_config.yaml \
  --checkpoint weights/epoch_300.pth \
  --split config/dataset/split/BTCV/validation.yaml \
  --output-dir predictions
```

### 不指定 case 列表

不传 `--cases` 和 `--split` 时，默认使用数据集中对应 mode 的 split：

```bash
python infer.py \
  --config config/train_config.yaml \
  --checkpoint weights/epoch_300.pth \
  --mode validation \
  --output-dir predictions
```

### infer.py 参数

- `--config, -c`：配置文件路径
- `--checkpoint, -w`：模型权重路径，未指定时使用配置中的 `RESUME`
- `--cases, -n`：要推断的 case 名称列表
- `--split`：包含 case 列表的 yaml 文件
- `--mode`：`validation` 或 `test`，默认 `validation`
- `--output-dir, -o`：预测结果保存目录，默认 `predictions`

### 推断输出

每个 case 会：

1. 打印该 case 的完整 metrics 报告。
2. 保存预测结果 `{output_dir}/{case_name}.npy`。
3. 保存可视化结果到 `{output_dir}/visualizations/`。
4. 2D 切片保存在 `{output_dir}/visualizations/2Dslider/`。

输出结构示例：

```text
predictions/
├── img0035.npy
├── img0036.npy
└── visualizations/
    ├── img0035.png
    ├── img0036.png
    └── 2Dslider/
        ├── img0035_slice_000.png
        ├── img0035_slice_001.png
        └── ...
```

说明：

- 推断结果保持模型输入分辨率，不恢复到原始分辨率。
- 3D 数据会使用 PyVista 生成 3D 效果图，同时输出包含 GT 的 2D 切片。
- 2D 数据输出到 `2Dslider/` 子文件夹。
- 所有可视化格式均为 `.png`。

## 7. 数据格式

### 目录结构

每个 case 为一个目录，内部包含 `image` 和 `mask` 子目录：

```text
datasets/processed/BTCV_CT/
├── img0001/
│   ├── image/
│   │   ├── 000.npy
│   │   ├── 001.npy
│   │   └── ...
│   └── mask/
│       ├── 000.npy
│       ├── 001.npy
│       └── ...
└── img0002/
    └── ...
```

每个 `.npy` 文件为对应 case 的一个切片。

### 数据集 split 文件

`config/dataset/split/{DATASET}/train.yaml`、`validation.yaml`、`test.yaml` 中保存 case 名称列表，例如：

```yaml
- img0001
- img0002
- img0003
```

## 8. 常见问题

### 1. 报 `Unknown model name`

检查 `config/train_config.yaml` 中的 `MODEL` 是否存在于 `config/model.yaml`。

### 2. 报 `DATASET.ROOT is required`

在配置文件 `DATASET` 下补充 `ROOT` 字段，指向处理后的数据根目录。

### 3. 报 `No cases to infer`

检查 `--cases` 中的 case 名称或 `--split` 指定的 yaml 文件是否存在且非空。

### 4. 无图形界面下可视化报错

将配置中的 `VISUALIZE.SHOW` 设置为 `false`，并使用 `SAVE_PATH` 保存图片。

### 5. 恢复训练

```yaml
RESUME: 'weights/epoch_50.pth'
```

或命令行：

```bash
python admin.py \
  --config config/train_config.yaml \
  --mode train \
  --resume weights/epoch_50.pth
```

模型权重、优化器、学习率调度器和历史记录会自动恢复。

# Repository Guidelines

## 项目结构与模块组织
核心代码在 `cs_ffn/`（CS-FFN 模块、测量矩阵、恢复算法、数据与工具）。入口脚本在 `scripts/`（训练、评估、GPT-2 激活采集与集成）。配置在 `configs/`，数据在 `data/`，权重默认输出到 `checkpoints/`。`tests/`、`notebooks/`、`experiments/` 目前为空，新增内容请按目录用途放置。

## 构建、测试与开发命令
- 环境：`pip install -r requirements.txt`，开发安装：`pip install -e .`
- 训练 ViT：`python scripts/train.py --config configs/default.yaml --data_dir /path/to/imagenet`
- 评估 ViT：`python scripts/evaluate.py --checkpoint checkpoints/best_model.pth --data_dir /path/to/imagenet`
- GPT-2 流程：`python scripts/collect_activations.py ...` → `python scripts/train_compressor.py ...` → `python scripts/integrate_and_eval.py ...`
- 测试（新增后）：`pytest`

## 编码风格与命名规范
Python 代码使用 4 空格缩进，遵循 PEP8。函数/变量使用 `snake_case`，类使用 `CamelCase`。建议使用 `black`、`isort`、`flake8` 格式化与静态检查（例如：`black cs_ffn scripts`）。

## 测试指南
测试框架为 pytest。新增测试放在 `tests/`，文件命名 `test_*.py`，函数命名 `test_*`。若涉及模型改动，建议添加最小可运行的单元或集成测试样例。

## 提交与 PR 指南
当前目录不是 Git 仓库，无法总结历史提交规范。建议提交信息使用简短祈使句并带范围（如 `scripts: add gpt2 eval mapping`）。PR 需说明变更目的、涉及配置、复现命令、指标对比（如准确率或 PPL）及运行资源。

## 配置与数据建议
优先通过 `configs/*.yaml` 和命令行参数控制实验，避免硬编码路径。不要提交大规模数据集或模型权重；若必须引用，说明来源与生成步骤。

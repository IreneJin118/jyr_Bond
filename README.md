# Bond

本课程项目 BOND 实现前缀导向的数据组织、跨行前缀 KV 复用及 CPU/GPU 重叠调度，以 DuckDB 上的 Movies 影评情感过滤为工作负载。 

## 代码结构

```text
jyr_bond/
  organizer.py                       行分区和列重排
  planner.py、processor.py           前缀树、批次规划和 GPU 推理
  scheduler.py                       CPU 准备与 GPU 执行调度
  query.py、database.py               影评过滤与 DuckDB 读写
experiments/
  bootstrap.py                       自动安装依赖、下载权重和运行实验
  reproduce.py                       环境预检、实验运行和结果校验
  run_benchmark.py、validate_results.py  计时和校验
  data/
    movies_4096.csv                   固定实验输入
    prepare_movies.py                 从源数据重建样本
  plot_local.py                       按需生成实测图
examples/duckdb/                      SQL 示例
tests/                                功能与正确性测试
results/                              实验结果
```

## 数据

`experiments/data/movies_4096.csv` 来自 Andrea Villa 的 *Massive Rotten Tomatoes Movies & Reviews*。固定输入取自 CC0-1.0 镜像提交 `5ce5155b0cd6e3a86d5a00fa9235a623ff352b92`，以完整电影表连接影评 CSV 的前 2 MiB，再用固定种子 `20261211` 抽取 4,096 条。1,024 行实验取同一文件的前 1,024 条。每次运行将 CSV 导入内存 DuckDB。 [原始数据](https://www.kaggle.com/datasets/andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews) · [CC0-1.0 镜像快照](https://huggingface.co/datasets/haoxianc/andrezaza_clapper-massive-rotten-tomatoes-movies-and-reviews/tree/5ce5155b0cd6e3a86d5a00fa9235a623ff352b92)

`movies_4096.csv` 的 SHA-256 为 `68b394ffcbbbbdd021c12f9681d3fa9f7ad0a53c22f6afa881fb38eef9e6d20f`。 [输入 CSV](experiments/data/movies_4096.csv)


## 一键复现

在项目根目录执行这一条命令。首次安装、下载权重、运行正式实验和校验结果会依次完成。

```bash
python3.12 -B -m experiments.bootstrap
```

运行环境需要 Linux x86_64、CPython 3.12（含 `venv`）和支持 CUDA 12.8 的 NVIDIA 驱动。本项目在单张 RTX 4090 上测量。首次运行会从清华 TUNA PyPI 镜像安装 Python 依赖，并从 `hf-mirror.com` 下载约 8 GB 的 Qwen3-4B 权重。固定的 PyTorch CUDA 12.8 安装包和 FlashAttention 预编译包分别来自 PyTorch 官方索引和 GitHub Releases。可用 `--pypi-index` 和 `--hf-endpoint` 分别更换 Python 包索引和模型下载地址。 [清华 PyPI 镜像](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/) · [HF-Mirror](https://hf-mirror.com/)

脚本会创建独立虚拟环境，安装 PyTorch 2.7.1+cu128、FlashAttention 2.8.0.post2 等依赖，检查 CUDA，下载指定版本的 Qwen3-4B，再用项目附带的 Movies CSV 自动运行 36 次正式计时（两种行数 × 六组 × 三次重复）。所有结果通过校验后，终端会打印 `Reproduction complete` 和结果目录。 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/#v271) · [FlashAttention 安装包](https://github.com/Dao-AILab/flash-attention/releases/expanded_assets/v2.8.0.post2) · [Qwen3-4B 权重版本](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)

环境、权重和结果默认保存在项目旁的 `jyr_Bond_reproduction/`。再运行同一条命令会复用环境和权重，并创建新的结果目录。想先快速跑通整个流程，可给同一条命令加 `--smoke`，只跑 12 次小规模实验。已有完整权重时，可加 `--model` 指定本地路径。

## 输出及校验

输出目录包含 `environment.json`、`candidate_query.sql`、`raw/*.json.gz`、`runs.csv`、`summary.csv` 和 `validation.json`。脚本自动检查实验组与重复次数、预测行覆盖及串行 D 组与重叠 E 组的逐行输出一致性。结果与校验报告可直接查看，绘图按需另行运行。

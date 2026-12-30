#!/usr/bin/env bash
# 一键复现：数据 -> 全部实验 -> 性能基准 -> 数据统计 -> 图表 -> 测试
set -e
cd "$(dirname "$0")/.."
python scripts/gen_data.py
python ml/train.py --all
python scripts/benchmark_recommend.py
python scripts/data_profile.py
python scripts/make_figures.py
python -m unittest discover -s tests -v
echo "结果已写入 reports/，启动服务: python app/main.py  -> http://127.0.0.1:8000"

#!/usr/bin/env python3
"""
parquet_peek.py - 快速查看 Parquet 文件结构和内容
用法: python parquet_peek.py <file.parquet> [选项]
"""

import sys
import argparse
import pandas as pd
import numpy as np


def peek(file_path, n_rows=5, show_schema=True, show_stats=True, col=None):
    print(f"\n{'='*60}")
    print(f"📄 文件: {file_path}")
    print(f"{'='*60}")

    df = pd.read_parquet(file_path)

    # Schema / 列信息
    if show_schema:
        print(f"\n📐 Schema ({len(df.columns)} 列, {len(df)} 行):")
        print("-" * 40)
        for c in df.columns:
            dtype = df[c].dtype
            null_count = df[c].isnull().sum()
            null_pct = null_count / len(df) * 100
            print(f"  {c:<30} {str(dtype):<15} null: {null_count} ({null_pct:.1f}%)")

    # 基础统计
    if show_stats:
        print(f"\n📊 数值列统计:")
        print("-" * 40)
        num_df = df.select_dtypes(include=[np.number])
        if not num_df.empty:
            print(num_df.describe().to_string())
        else:
            print("  (无数值列)")

    # 查看特定列
    if col:
        if col in df.columns:
            print(f"\n🔍 列 '{col}' 详情:")
            print("-" * 40)
            s = df[col]
            print(f"  类型: {s.dtype}")
            print(f"  唯一值数量: {s.nunique()}")
            if s.dtype == object or str(s.dtype) == 'string':
                print(f"  前10个唯一值: {s.dropna().unique()[:10].tolist()}")
                print(f"\n  Value Counts (Top 10):")
                print(s.value_counts().head(10).to_string())
            else:
                print(f"  min: {s.min()}, max: {s.max()}, mean: {s.mean():.4f}")
        else:
            print(f"\n⚠️  列 '{col}' 不存在")

    # 前 N 行输出到 jsonl
    import json
    import os
    jsonl_path = os.path.splitext(file_path)[0] + f"_peek{n_rows}.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for _, row in df.head(n_rows).iterrows():
            f.write(json.dumps(row.to_dict(), ensure_ascii=False, default=str) + "\n")
    print(f"\n💾 前 {n_rows} 行已保存到: {jsonl_path}")

    # 如果有 list/dict 类型列，单独展示一条
    nested_cols = [c for c in df.columns if df[c].dtype == object and
                   df[c].dropna().apply(lambda x: isinstance(x, (list, dict))).any()]
    if nested_cols:
        print(f"\n🗂  嵌套列 (list/dict)，展示第1行:")
        print("-" * 40)
        for c in nested_cols:
            val = df[c].dropna().iloc[0]
            print(f"\n  [{c}]:")
            print(f"    类型: {type(val).__name__}")
            if isinstance(val, list):
                print(f"    长度: {len(val)}")
                print(f"    前3项: {val[:3]}")
            elif isinstance(val, dict):
                print(f"    keys: {list(val.keys())}")

    print(f"\n{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="快速查看 Parquet 文件")
    parser.add_argument("file", help="parquet 文件路径")
    parser.add_argument("-n", "--rows", type=int, default=5, help="预览行数 (默认5)")
    parser.add_argument("--no-schema", action="store_true", help="不显示 schema")
    parser.add_argument("--no-stats", action="store_true", help="不显示统计")
    parser.add_argument("--col", type=str, default=None, help="深入查看某一列")
    args = parser.parse_args()

    peek(
        args.file,
        n_rows=args.rows,
        show_schema=not args.no_schema,
        show_stats=not args.no_stats,
        col=args.col,
    )


if __name__ == "__main__":
    main()
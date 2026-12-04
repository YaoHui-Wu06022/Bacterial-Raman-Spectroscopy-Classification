"""训练 workflow 的命令行适配。"""

from __future__ import annotations

import argparse


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """注册末层训练所需的数据集和输出位置参数。"""
    parser.add_argument("--dataset", default=None, help="数据集标识；默认按 profile 归属解析")
    parser.add_argument("--profile", required=True, help="常规数据集 profile 标识")
    parser.add_argument("--experiment-dir", default=None, help="固定实验根目录")
    parser.add_argument("--resume-run-dir", default=None, help="从指定模型槽位目录恢复训练")
    parser.add_argument("--parent-loss-weight", type=float, default=None, help="上层 Focal 辅助损失权重，省略时使用训练配置")
    parser.set_defaults(run_command=run_command)


def run_command(args: argparse.Namespace) -> int:
    """构建训练请求并调用 workflow。"""
    from ramanv2.core.config import build_config
    from ramanv2.data.profiles import resolve_selection
    from ramanv2.experiments.snapshot import load_run_snapshot
    from ramanv2.training.workflow import TrainRequest, run_training

    selection = resolve_selection(args.dataset, args.profile)
    spec = selection.spec
    experiment_dir = args.experiment_dir
    values = {
        "dataset_id": spec.dataset_id,
        "profile_id": selection.profile.profile_id,
        "label_schema": selection.hierarchy.label_schema,
        "bad_bands": spec.bad_bands,
    }
    if args.resume_run_dir is not None:
        snapshot = load_run_snapshot(args.resume_run_dir, experiment_dir)
        if snapshot.config.dataset.dataset_id != spec.dataset_id:
            raise ValueError("续训实验与所选数据集不一致")
        experiment_dir = snapshot.experiment_dir
        values = snapshot.config.to_dict()
    if args.parent_loss_weight is not None:
        values["parent_loss_weight"] = args.parent_loss_weight
    request = TrainRequest(
        config=build_config(values),
        experiment_dir=experiment_dir,
        resume_run_dir=args.resume_run_dir,
        selection=selection,
    )
    run_training(request)
    return 0

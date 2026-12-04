"""evaluation 命令参数解析与延迟分发。"""

from __future__ import annotations

import argparse


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """注册模型评估和 PCA-SVM baseline 两个子命令。"""
    targets = parser.add_subparsers(dest="target", required=True)
    model = targets.add_parser("model", help="评估深度模型槽位")
    baseline = targets.add_parser("baseline", help="运行 PCA-SVM baseline")
    _configure_model_parser(model)
    _configure_baseline_parser(baseline)


def run_command(args: argparse.Namespace) -> int:
    """执行全局模型或 PCA-SVM 的验证评估。"""
    from ramanv2.evaluation.slot_flow import evaluate_slot_bundle

    if args.target == "model":
        result_dir = evaluate_slot_bundle(
            args.source_dir,
            level_name=args.level,
            device="cpu" if args.cpu else None,
            include_model=True,
            include_baseline=False,
        ).model_result_dir
    else:
        from ramanv2.evaluation.pca_svm import BaselineSpec

        spec = BaselineSpec(
            all_channels_enable=args.all_channels_enable,
            pca_components=getattr(args, "pca_components", BaselineSpec.pca_components),
            svm_c=args.svm_c,
            svm_kernel=args.svm_kernel,
            svm_gamma=args.svm_gamma,
            random_state=args.random_state,
        )
        result_dir = evaluate_slot_bundle(
            args.source_dir,
            level_name=args.level,
            include_model=False,
            include_baseline=True,
            baseline_spec=spec,
        ).baseline_result_dir
    print(result_dir)
    return 0


def _configure_model_parser(parser: argparse.ArgumentParser) -> None:
    """注册深度模型槽位评估参数。"""
    _add_common_options(parser)
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    parser.set_defaults(run_command=run_command)


def _configure_baseline_parser(parser: argparse.ArgumentParser) -> None:
    """注册 PCA-SVM baseline 参数。"""
    _add_common_options(parser)
    parser.add_argument("--all-channels", action="store_true", dest="all_channels_enable")
    parser.add_argument("--pca-components", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--svm-c", type=float, default=1.0)
    parser.add_argument("--svm-kernel", default="rbf")
    parser.add_argument("--svm-gamma", default="scale")
    parser.add_argument("--random-state", type=int, default=42)
    parser.set_defaults(run_command=run_command)


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    """注册评估目标共有的模型槽位和层级参数。"""
    parser.add_argument("--source-dir", required=True, help="模型槽位目录")
    parser.add_argument("--level", help="可选校验项，须与实验模型一致")

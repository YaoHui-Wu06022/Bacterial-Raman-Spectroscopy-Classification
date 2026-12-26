"""analysis 命令参数解析。"""

from __future__ import annotations

import argparse


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source-dir", required=True, help="实验根目录")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--ig-amp", action=argparse.BooleanOptionalAction, default=None,
        help="临时启用或关闭 IG 的 BF16 混合精度（仅原生 BF16 CUDA 生效），省略时沿用实验配置",
    )
    parser.set_defaults(run_command=run_command)


def run_command(args: argparse.Namespace) -> int:
    from ramanv2.analysis.interpret import interpret_slot

    device = "cpu" if args.cpu else None
    print(interpret_slot(args.source_dir, device, ig_amp_enable=args.ig_amp))
    return 0

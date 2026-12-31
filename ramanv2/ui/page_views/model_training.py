"""训练配置与远程平台数据包导出页面。"""

from __future__ import annotations

import contextlib
import io
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from ramanv2.core.config import build_config
from ramanv2.packaging.platform_bundle import DATA_ARCHIVE_NAME, build_platform_bundle
from ramanv2.ui.components.workbench import render_stats
from ramanv2.ui.read_cache import cached_build_issue, cached_training_summary
from ramanv2.ui.page_state import (
    INVALIDATE_TRAINING,
    UI_ACTION_ERRORS,
    invalidate_ui_cache,
    load_page_state,
    render_action_error,
    ui_cache_version,
)


BATCH_SIZES = (8, 16, 32, 48, 64, 96, 128)
WORKER_COUNTS = (-1, 0, 1, 2, 4, 8, 16)
TARGET_POINTS = (256, 512, 896, 1024, 2048)
LOG_MAX_LINES = 400
LOG_FLUSH_SECONDS = 0.3


class _LogStream(io.TextIOBase):
    """把训练过程的 stdout/stderr 分行缓存，并节流刷新到页面占位符。"""

    def __init__(self, placeholder) -> None:
        self._placeholder = placeholder
        self._lines: list[str] = []
        self._buffer = ""
        self._last_flush = 0.0

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        self._buffer += text
        parts = re.split(r"[\r\n]", self._buffer)
        self._buffer = parts.pop()
        for line in parts:
            line = line.strip()
            if not line:
                continue
            # 进度条反复覆盖同一行，只保留最新一条。
            if line.startswith("Epoch ") and self._lines and self._lines[-1].startswith("Epoch "):
                self._lines[-1] = line
            else:
                self._lines.append(line)
        del self._lines[:-LOG_MAX_LINES]
        if time.monotonic() - self._last_flush >= LOG_FLUSH_SECONDS:
            self.flush()
        return len(text)

    def flush(self) -> None:
        self._last_flush = time.monotonic()
        self._placeholder.code("\n".join(self._lines) or "等待训练日志…", language="text")


def render_training_page(context) -> None:
    """渲染本地训练与数据包导出两个相互独立的操作区。"""
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(width="content"):
            st.title("训练配置", anchor=False)
        if st.button("重新扫描", key="scan_training", icon=":material/refresh:"):
            invalidate_ui_cache("training")
    state = load_page_state(context)
    report = state.dataset_builds.get("full_init")
    if report and report.get("status") == "pending":
        st.warning("母本有待同步的日期，请先在「数据集获取」更新 init 和 init_test。")
        return
    if context.is_build_report_stale(report):
        st.warning("分类配置已变化，请先在「数据集获取」重建 init 和 train")
        return
    profile = context.profile()
    profile_id = profile.profile_id
    profile_hierarchy = context.hierarchy
    try:
        train_dir = context.training_dir(profile)
    except FileNotFoundError as error:
        st.info(str(error))
        return
    levels = profile_hierarchy.levels
    version = ui_cache_version("training")
    issue = cached_build_issue(train_dir, version)
    try:
        summary = None if issue else cached_training_summary(str(train_dir.resolve()), version, len(levels))
    except UI_ACTION_ERRORS as error:
        summary, issue = None, str(error)
    if issue:
        st.warning(issue)
    elif summary is None:
        st.info(f"未找到可训练数据：{train_dir}")
    else:
        total, counts = summary
        render_stats(
            ("训练光谱", "monitor_heart", total, "条"),
            ("分类层级", "account_tree", len(levels), "层"),
            *((f"第{i}层 · {level.display_name}", "category", count, "个")
              for i, (level, count) in enumerate(zip(levels, counts), 1)),
        )
        st.caption(f"训练目录：{train_dir}　·　目标：{levels[-1].display_name}（全类别，跨日期合并统计）")
    values = _render_config_controls(profile_id, context, profile_hierarchy)

    if st.button("开始本地训练", type="primary", disabled=summary is None, icon=":material/play_arrow:"):
        import torch
        from ramanv2.training.workflow import TrainRequest, run_training

        try:
            request = TrainRequest(config=build_config(values), train_dir=train_dir)
            if request.config.execution.use_gpu and not torch.cuda.is_available():
                raise RuntimeError("当前环境没有可用的 GPU 加速。请检查显卡驱动和 PyTorch，或取消勾选「使用显卡」。")
            device_name = torch.cuda.get_device_name(0) if request.config.execution.use_gpu else "CPU"
            with st.status("正在准备训练…", expanded=True) as status:
                status.write("正在加载数据索引和训练配置。")
                status.write(f"训练设备：{device_name}")
                status.write("训练任务运行中，可在下方查看实时日志。")
                log_placeholder = st.empty()
                stream = _LogStream(log_placeholder)
                stream.flush()
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                    run_training(request)
                stream.flush()
                status.update(label="训练完成", state="complete", expanded=False)
            invalidate_ui_cache(*INVALIDATE_TRAINING)
            st.success("本地训练完成")
            st.caption("结果和类别映射已保存到实验目录")
        except UI_ACTION_ERRORS as error:
            render_action_error("本地训练", error)

    _render_platform_export(
        context.default_profile_id,
        context.dataset_spec.display_name,
        context.bundle_root,
    )


def _select_number(column, label, choices, default, key, *, slider=False):
    """保留配置中的非预设值，避免页面覆盖实际训练参数。"""
    options = sorted({*choices, default})
    if slider:
        return column.select_slider(label, options=options, value=default, key=key)
    return column.selectbox(label, options, index=options.index(default), key=key)


def _select_loader_worker_count(column, label: str, configured: int, *, key: str) -> int:
    # Windows 的 Streamlit 训练默认在当前进程加载，避免自动启动 spawn worker。
    default = max(0, configured) if os.name == "nt" else max(-1, configured)
    return _select_number(column, f"{label}（-1=按 CPU 自动，0=当前进程）", WORKER_COUNTS, default, key)


@st.fragment(parallel=True)
def _render_gpu_status() -> None:
    """单独加载 PyTorch 并检测显卡，配置控件和打包入口可先显示。"""
    import torch

    if torch.cuda.is_available():
        backend = f"ROCm/HIP {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}"
        st.caption(f"GPU：{torch.cuda.get_device_name(0)}（{backend}）")
    else:
        st.warning("当前环境没有可用的 GPU 加速。")


def _render_config_controls(profile_id: str, context, hierarchy) -> dict[str, Any]:
    """用中文点击控件生成现有 build_config 所需的局部覆盖值。"""
    dataset_values = {
        "dataset_id": context.dataset_id,
        "profile_id": profile_id,
        "label_schema": hierarchy.label_schema,
        "bad_bands": context.bad_bands,
    }
    defaults = build_config(dataset_values)
    training = defaults.training
    input_config = defaults.input
    model = defaults.model
    execution = defaults.execution
    weight_decays = (0.0, 1e-5, 1e-4, 1e-3, 3e-3)

    params, network, losses = st.tabs(["训练参数", "输入与网络", "损失与增强"])
    with params.container(horizontal=True, vertical_alignment="center"):
        use_gpu = st.checkbox("使用显卡", value=execution.use_gpu, key="training_gpu")
        use_amp = st.checkbox("使用混合精度", value=bool(execution.use_amp), key="training_amp")
        deterministic = st.checkbox("启用确定性训练", value=execution.deterministic, key="training_deterministic")
        if use_gpu:
            _render_gpu_status()
    epochs, patience, split = params.columns(3)
    batch, seed, rate, decay = params.columns(4)
    train_workers, val_workers = params.columns(2)
    norm, backbone = network.columns(2)
    points, block, encoder, pooling = network.columns(4)
    values: dict[str, Any] = {
        **dataset_values,
        "epochs": epochs.slider("训练轮数", 1, 300, int(training.epochs), key="training_epochs"),
        "patience": patience.slider("早停等待轮数", 1, 150, int(training.patience), key="training_patience"),
        "train_split": split.slider("训练集比例", 0.50, 0.95, float(training.train_split), 0.05, key="training_split"),
        "batch_size": _select_number(batch, "批大小", BATCH_SIZES, training.batch_size, "training_batch"),
        "seed": seed.number_input(
            "随机种子",
            min_value=0,
            max_value=999_999,
            value=int(execution.seed),
            step=1,
            key="training_seed",
        ),
        "learning_rate": _select_number(rate, "学习率", (1e-5, 5e-5, 1e-4, 2e-4, 4e-4, 1e-3), training.learning_rate, "training_lr"),
        "weight_decay": _select_number(decay, "权重衰减", weight_decays, training.weight_decay, "training_decay"),
        "train_loader_num_workers": _select_loader_worker_count(
            train_workers, "数据加载进程数", training.train_loader_num_workers, key="training_workers",
        ),
        "val_loader_num_workers": _select_loader_worker_count(
            val_workers, "验证加载进程数", training.val_loader_num_workers, key="validation_workers",
        ),
        "use_gpu": use_gpu,
        "use_amp": use_amp,
        "deterministic": deterministic,
        "norm_method": norm.radio("输入归一化", ("SNV 标准化", "不归一化"), index=0 if input_config.norm_method == "snv" else 1, horizontal=True, key="training_norm"),
        "target_points": _select_number(points, "输入点数", TARGET_POINTS, input_config.target_points, "training_points"),
        "backbone_type": backbone.radio("模型主干", ("卷积网络", "直接输入"), index=0 if model.backbone_type == "cnn" else 1, horizontal=True, key="training_backbone"),
        "cnn_block_type": block.selectbox("卷积模块", ("ResNet", "ResNeXt"), index=1 if model.cnn_block_type == "resnext" else 0, key="training_block"),
        "encoder_type": encoder.selectbox("序列编码器", ("Transformer", "LSTM", "不使用"), index={"transformer": 0, "lstm": 1, "none": 2}.get(model.encoder_type, 0), key="training_encoder"),
        "pooling_type": pooling.selectbox("特征池化", ("注意力池化", "统计池化"), index=0 if model.pooling_type == "attn" else 1, key="training_pooling"),
    }
    dual_view_use = network.checkbox("双塔双视角（SNV+Smooth / SNV+D1）", value=input_config.dual_view_use, key="training_dual_view")
    values["dual_view_use"] = dual_view_use
    smooth, derivative = network.columns(2)
    if dual_view_use:
        smooth.checkbox("加入平滑谱（双塔自动启用）", value=True, disabled=True, key="training_smooth_locked")
        derivative.checkbox("加入一阶导谱（双塔自动启用）", value=True, disabled=True, key="training_d1_locked")
        values["smooth_use"] = True
        values["d1_use"] = True
    else:
        values["smooth_use"] = smooth.checkbox("加入平滑谱", value=input_config.smooth_use, key="training_smooth")
        values["d1_use"] = derivative.checkbox("加入一阶导谱", value=input_config.d1_use, key="training_d1")
    with params.expander("更多训练设置", expanded=False):
        left, right = st.columns(2)
        values["loader_pin_memory"] = left.checkbox("固定内存加载", value=training.loader_pin_memory, key="training_pin")
        values["loader_persistent_workers"] = right.checkbox("保持加载进程", value=bool(training.loader_persistent_workers), key="training_persistent")
        values["loader_prefetch_factor"] = _select_number(st, "预取批次数", (1, 2, 4, 8), training.loader_prefetch_factor, "training_prefetch")
        values["grad_clip_norm"] = _select_number(left, "梯度裁剪", (0.0, 1.0, 2.0, 5.0, 10.0), training.grad_clip_norm, "training_clip", slider=True)
        values["scheduler_eta_min"] = _select_number(right, "最低学习率", (0.0, 1e-6, 1e-5, 1e-4), training.scheduler_eta_min, "training_eta", slider=True)
        values["gamma"] = _select_number(left, "Focal Loss 权重", (0.0, 0.5, 1.0, 1.2, 2.0), training.gamma, "training_gamma", slider=True)
        values["head_dropout"] = _select_number(right, "分类头特征 Dropout", (0.0, 0.1, 0.2, 0.3, 0.4), model.head_dropout, "training_head_dropout", slider=True)
        values["cosine_head"] = left.checkbox("使用余弦分类头 (Cosine Head)", value=model.cosine_head, key="training_cosine_head")
        values["early_stop_w_f1"] = _select_number(left, "早停 F1 权重", (0.0, 0.25, 0.5, 0.6, 0.75, 1.0), training.early_stop_w_f1, "training_stop_f1", slider=True)
        values["early_stop_w_acc"] = _select_number(right, "早停准确率权重", (0.0, 0.25, 0.4, 0.5, 0.75, 1.0), training.early_stop_w_acc, "training_stop_acc", slider=True)
        values["se_use"] = right.checkbox("启用通道注意力", value=model.se_use, key="training_se")
    align, supcon, ema = losses.columns(3)
    values["use_align_loss"] = align.checkbox("Align Loss", value=training.use_align_loss, key="training_align")
    values["use_supcon_loss"] = supcon.checkbox("SupCon Loss", value=training.use_supcon_loss, key="training_supcon")
    values["use_ema"] = ema.checkbox("EMA", value=training.use_ema, key="training_ema")
    if len(hierarchy.level_names) == 2:
        values["parent_loss_weight"] = losses.number_input(
            f"{hierarchy.levels[0].display_name}分类辅助损失权重",
            min_value=0.0,
            value=training.parent_loss_weight,
            step=0.05,
            key="training_parent_loss_weight",
        )
    mixup_columns = losses.columns([1, 2], vertical_alignment="center")
    mixup_enable = mixup_columns[0].checkbox(
        "同标签 Mixup",
        value=training.use_mixup,
        key="training_mixup",
    )
    values["use_mixup"] = mixup_enable
    values["p_mixup"] = mixup_columns[1].slider(
        "Mixup 样本概率",
        0.0,
        0.30,
        float(training.p_mixup),
        0.05,
        key="training_mixup_p",
        disabled=not mixup_enable,
    )
    values["norm_method"] = "snv" if values["norm_method"] == "SNV 标准化" else "none"
    values["backbone_type"] = "cnn" if values["backbone_type"] == "卷积网络" else "direct"
    values["cnn_block_type"] = "resnext" if values["cnn_block_type"] == "ResNeXt" else "resnet"
    values["encoder_type"] = {"Transformer": "transformer", "LSTM": "lstm", "不使用": "none"}[values["encoder_type"]]
    values["pooling_type"] = "attn" if values["pooling_type"] == "注意力池化" else "stat"
    return values


def _render_platform_export(profile_id: str, display_name: str, bundle_root: Path) -> None:
    base_dir = bundle_root / profile_id
    report_key = f"platform_bundle_report_{profile_id}"
    with st.container(horizontal=True, vertical_alignment="center", key="export_panel"):
        with st.container(width="content", gap="xsmall"):
            st.subheader("远程平台数据包", anchor=False)
            st.caption(f"{display_name}　·　输出目录：{base_dir}/<日期时间>")
        export = st.button(f"生成 {DATA_ARCHIVE_NAME} 和 ramanv2.zip", icon=":material/inventory_2:")
    if export:
        output_dir = base_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            with st.spinner("正在生成数据包…"):
                report = build_platform_bundle(profile_id, output_dir)
            st.session_state[report_key] = report
            st.success("数据包生成完成")
        except UI_ACTION_ERRORS as error:
            render_action_error("数据包生成", error)
    report = st.session_state.get(report_key)
    if isinstance(report, dict):
        data_report = report.get("data_archive", {})
        package_report = report.get("package_archive", {})
        if isinstance(data_report, dict) and isinstance(package_report, dict):
            st.write(f"样本数量：{report.get('sample_count', 0)}")
            st.write(f"分阶段样本数：{report.get('sample_counts', {})}")
            st.write(f"数据包路径：{data_report.get('output_path', '')}")
            st.write(f"源码包路径：{package_report.get('output_path', '')}")

"""训练配置与远程平台数据包导出页面。"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import torch
import streamlit as st

from ramanv2.core.config import build_config
from ramanv2.packaging.platform_bundle import DATA_ARCHIVE_NAME, build_platform_bundle
from ramanv2.data.runtime.index import DatasetIndex
from ramanv2.training.workflow import TrainRequest, run_training
from ramanv2.ui.read_cache import cached_dataset_index, cached_file_bytes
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
    st.title("训练配置")
    state = load_page_state(context)
    report = state.dataset_builds.get("full_init")
    if isinstance(report, dict):
        signature = report.get("hierarchy_signature")
        if signature is not None and signature != context.dataset_spec.hierarchy_signature():
            st.warning("层级配置已变化，请先在「数据集获取」重建 init 和 train")
            return
    profile = context.profile()
    profile_id = profile.profile_id
    profile_hierarchy = context.hierarchy
    try:
        train_dir = context.training_dir(profile)
    except FileNotFoundError as error:
        st.info(str(error))
        return
    index = cached_dataset_index(
        str(train_dir.resolve()),
        ui_cache_version("training"),
        json.dumps(profile_hierarchy.to_payload(), ensure_ascii=False, sort_keys=True),
    )
    if index is None:
        st.info(f"未找到可训练数据：{train_dir}")
    else:
        _render_dataset_summary(index, train_dir, flat=profile_hierarchy.is_flat)

    st.subheader("训练范围")
    scope = _render_training_scope(index)
    values = _render_config_controls(profile_id, context, profile_hierarchy)

    if st.button("开始本地训练", type="primary", disabled=index is None, width="stretch"):
        try:
            request = _build_train_request(values, scope)
            if request.config.execution.use_gpu and not torch.cuda.is_available():
                raise RuntimeError(
                    "当前 UI 使用的 Python 环境没有可用 CUDA。请用项目虚拟环境启动："
                    " .venv\\Scripts\\python.exe -m streamlit run app.py"
                )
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
            st.caption("结果和层级元数据已保存到实验目录")
        except UI_ACTION_ERRORS as error:
            render_action_error("本地训练", error)

    _render_platform_export(
        context.default_profile_id,
        context.dataset_spec.display_name,
        context.bundle_root,
    )


def _render_dataset_summary(index: DatasetIndex, train_dir: Path, *, flat: bool = False) -> None:
    st.caption(f"训练目录：{train_dir}")
    metrics = st.columns(2 + len(index.level_names))
    metrics[0].metric("数量", f"{len(index)} 条")
    metrics[1].metric("层数", f"{len(index.level_names)} 层")
    class_counts = index.num_classes_by_level
    for number, level_name in enumerate(index.level_names, 1):
        metrics[number + 1].metric(f"第{number}层总类别数", f"{class_counts[level_name]} 个")
    if flat:
        st.caption("第1层按类别统计，同类别跨日期合并")
    elif len(index.level_names) == 2:
        st.caption("第1层按属、第2层按种统计，跨日期合并")
    else:
        st.caption("按层级统计，同类别跨日期合并")


def _render_training_scope(index: DatasetIndex | None) -> dict[str, object]:
    if index is None:
        return {"level_name": "level_1", "parent_name": None}
    level_labels = {f"第{number}层": name for number, name in enumerate(index.level_names, 1)}
    selected_level = st.selectbox("训练层级", list(level_labels), key="training_level")
    level_name = level_labels[selected_level]
    parent_level = index.get_parent_level(level_name)
    parent_name = None
    global_head_enable = False
    if parent_level is not None:
        global_head_enable = st.checkbox(
            "训练该层全局模型（不区分父类）",
            key="training_global_head",
        )
        if global_head_enable:
            st.caption("训练该层全局模型，不选父类")
        else:
            parent_names = index.get_class_names(parent_level)
            parent_name = st.selectbox("训练父类", parent_names, key="training_parent")
    else:
        st.caption("当前层级无父类，训练全局模型")
    return {
        "level_name": level_name,
        "parent_name": parent_name,
        "global_head_enable": global_head_enable,
    }


def _select_loader_worker_count(label: str, configured: int, *, key: str) -> int:
    # Windows 的 Streamlit 训练默认在当前进程加载，避免自动启动 spawn worker。
    default = max(0, configured) if os.name == "nt" else max(-1, configured)
    options = sorted({*WORKER_COUNTS, default})
    return st.selectbox(
        f"{label}（-1=按 CPU 自动，0=当前进程）",
        options,
        index=options.index(default),
        key=key,
    )


def _render_config_controls(profile_id: str, context, hierarchy) -> dict[str, Any]:
    """用中文点击控件生成现有 build_config 所需的局部覆盖值。"""
    defaults = build_config(
        {
            "dataset_id": context.dataset_id,
            "profile_id": profile_id,
            "label_schema": hierarchy.label_schema,
            "bad_bands": context.bad_bands,
        }
    )
    training = defaults.training
    input_config = defaults.input
    model = defaults.model
    execution = defaults.execution
    epoch_default = int(training.epochs)
    patience_default = int(training.patience)
    split_default = float(training.train_split)
    batch_default = int(training.batch_size)
    persistent_default = bool(training.loader_persistent_workers)
    amp_default = bool(execution.use_amp)

    use_gpu = st.checkbox("使用显卡", value=execution.use_gpu, key="training_gpu")
    if use_gpu and torch.cuda.is_available():
        st.caption(f"GPU：{torch.cuda.get_device_name(0)}（CUDA {torch.version.cuda}）")
    elif use_gpu:
        st.warning("未检测到 CUDA；训练时会提示启动虚拟环境")
    values: dict[str, Any] = {
        "dataset_id": context.dataset_id,
        "label_schema": hierarchy.label_schema,
        "bad_bands": context.bad_bands,
        "profile_id": profile_id,
        "epochs": st.slider("训练轮数", 1, 300, epoch_default, key="training_epochs"),
        "patience": st.slider("早停等待轮数", 1, 150, patience_default, key="training_patience"),
        "train_split": st.slider("训练集比例", 0.50, 0.95, split_default, 0.05, key="training_split"),
        "batch_size": st.selectbox("批大小", BATCH_SIZES, index=BATCH_SIZES.index(batch_default), key="training_batch"),
        "seed": st.number_input(
            "随机种子",
            min_value=0,
            max_value=999_999,
            value=int(execution.seed),
            step=1,
            key="training_seed",
        ),
        "learning_rate": st.selectbox("学习率", (1e-5, 5e-5, 1e-4, 2e-4, 4e-4, 1e-3), index=4, key="training_lr"),
        "weight_decay": st.selectbox("权重衰减", (0.0, 1e-5, 1e-4, 1e-3), index=2, key="training_decay"),
        "train_loader_num_workers": _select_loader_worker_count(
            "数据加载进程数", training.train_loader_num_workers, key="training_workers",
        ),
        "val_loader_num_workers": _select_loader_worker_count(
            "验证加载进程数", training.val_loader_num_workers, key="validation_workers",
        ),
        "use_gpu": use_gpu,
        "use_amp": st.checkbox("使用混合精度", value=amp_default, key="training_amp"),
        "deterministic": st.checkbox("启用确定性训练", value=execution.deterministic, key="training_deterministic"),
        "norm_method": st.radio("输入归一化", ("SNV 标准化", "不归一化"), index=0 if input_config.norm_method == "snv" else 1, key="training_norm"),
        "smooth_use": st.checkbox("加入平滑谱", value=input_config.smooth_use, key="training_smooth"),
        "d1_use": st.checkbox("加入一阶导谱", value=input_config.d1_use, key="training_d1"),
        "target_points": st.selectbox("输入点数", TARGET_POINTS, index=TARGET_POINTS.index(input_config.target_points), key="training_points"),
        "backbone_type": st.radio("模型主干", ("卷积网络", "直接输入"), index=0 if model.backbone_type == "cnn" else 1, key="training_backbone"),
        "cnn_block_type": st.selectbox("卷积模块", ("ResNet", "ResNeXt"), index=1 if model.cnn_block_type == "resnext" else 0, key="training_block"),
        "encoder_type": st.selectbox("序列编码器", ("Transformer", "LSTM", "不使用"), index={"transformer": 0, "lstm": 1, "none": 2}.get(model.encoder_type, 0), key="training_encoder"),
        "pooling_type": st.selectbox("特征池化", ("注意力池化", "统计池化"), index=0 if model.pooling_type == "attn" else 1, key="training_pooling"),
    }
    with st.expander("更多训练设置", expanded=False):
        values["loader_pin_memory"] = st.checkbox("固定内存加载", value=training.loader_pin_memory, key="training_pin")
        values["loader_persistent_workers"] = st.checkbox("保持加载进程", value=persistent_default, key="training_persistent")
        values["loader_prefetch_factor"] = st.selectbox("预取批次数", (1, 2, 4, 8), index=1, key="training_prefetch")
        values["grad_clip_norm"] = st.select_slider("梯度裁剪", options=(0.0, 1.0, 2.0, 5.0, 10.0), value=training.grad_clip_norm, key="training_clip")
        values["scheduler_eta_min"] = st.select_slider("最低学习率", options=(0.0, 1e-6, 1e-5, 1e-4), value=training.scheduler_eta_min, key="training_eta")
        values["gamma"] = st.select_slider("Focal Loss 权重", options=(0.0, 0.5, 1.0, 1.2, 2.0), value=training.gamma, key="training_gamma")
        values["early_stop_w_f1"] = st.select_slider("早停 F1 权重", options=(0.0, 0.25, 0.5, 0.6, 0.75, 1.0), value=training.early_stop_w_f1, key="training_stop_f1")
        values["early_stop_w_acc"] = st.select_slider("早停准确率权重", options=(0.0, 0.25, 0.4, 0.5, 0.75, 1.0), value=training.early_stop_w_acc, key="training_stop_acc")
        values["se_use"] = st.checkbox("启用通道注意力", value=model.se_use, key="training_se")
    loss_columns = st.columns(3)
    values["use_align_loss"] = loss_columns[0].checkbox(
        "Align Loss",
        value=training.use_align_loss,
        key="training_align",
    )
    values["use_supcon_loss"] = loss_columns[1].checkbox(
        "SupCon Loss",
        value=training.use_supcon_loss,
        key="training_supcon",
    )
    values["use_ema"] = loss_columns[2].checkbox(
        "EMA",
        value=training.use_ema,
        key="training_ema",
    )
    mixup_columns = st.columns([1, 2])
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


def _build_train_request(values: dict[str, Any], scope: dict[str, object]) -> TrainRequest:
    config = build_config(values)
    return TrainRequest(
        config=config,
        level_name=str(scope["level_name"]),
        parent_name=scope.get("parent_name"),
        global_head_enable=bool(scope.get("global_head_enable", False)),
    )


def _render_platform_export(profile_id: str, display_name: str, bundle_root: Path) -> None:
    st.divider()
    st.subheader("远程平台数据包")
    output_dir = bundle_root / profile_id
    report_key = f"platform_bundle_report_{profile_id}"
    st.caption(f"当前数据集：{display_name}；输出目录：{output_dir}")
    if st.button(f"生成 {DATA_ARCHIVE_NAME} 和 ramanv2.zip", width="stretch"):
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
        _render_download_buttons(report)
    else:
        default_report = {
            "data_archive": {"output_path": str(output_dir / DATA_ARCHIVE_NAME)},
            "package_archive": {"output_path": str(output_dir / "ramanv2.zip")},
        }
        _render_download_buttons(default_report)


def _render_download_buttons(report: dict[str, object]) -> None:
    data_report = report.get("data_archive", {})
    package_report = report.get("package_archive", {})
    for label, item, key in (
        (f"下载 {DATA_ARCHIVE_NAME}", data_report, "download_data_npz"),
        ("下载 ramanv2.zip", package_report, "download_ramanv2_zip"),
    ):
        if not isinstance(item, dict):
            continue
        path = Path(str(item.get("output_path", "")))
        if path.is_file():
            stat = path.stat()
            data = cached_file_bytes(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
            st.download_button(label, data, file_name=path.name, key=key)

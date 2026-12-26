"""init 生成前的全库异质性分析。

每个来源夹独立筛查少数子簇、局部异峰、成对偏离和整谱偏离。
所有检出光谱默认勾选，仅生成分析报告，不移动文件、不写流水线状态。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from ramanv2.data.arc_data import iter_arc_data_paths, read_arc_data
from ramanv2.data.naming import SPECIAL_FOLDER_NAMES, is_supplement_source_dir, parse_folder_prefix, parse_training_source
from ramanv2.common.paths import build_natural_key
from ramanv2.core.config import DataBuildConfig, InputConfig
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.core.input_spec import build_input_spec, build_preprocess_kwargs
from ramanv2.spectra.axis import build_wn_ref, expected_wavenumbers
from ramanv2.spectra.normalize import normalize_spectrum
from ramanv2.spectra.preprocess import preprocess_single_spectrum, smooth_valid_bands


INPUT_CONFIG = InputConfig()
BUILD_CONFIG = DataBuildConfig()
MIN_REVIEW_SAMPLES = 10
MIN_FOLDER_SAMPLES = 5
MIN_CLUSTER_SIZE = 3
N_CLUSTERS = 2
MINORITY_FRACTION_SPLIT = 0.20
SUBCLUSTER_RATIO_SPLIT = 0.70
# 少数簇质心必须与多数簇确实分开，避免随机二分被当成可剔除子簇。
AUTO_MIN_SEPARATION = 0.05
TOP_BANDS = 5
BAND_MERGE_GAP = 2

EXTRA_SOURCE_PREFIX = "extra"
COSMIC_SOURCE = "cosmic"
EXTRA_SOURCE = "extra"
VERDICT_MINORITY = "少数样本子簇"
LOCAL_PEAK = "局部异峰"
PAIR_DEVIATION = "成对偏离"
SPECTRUM_DEVIATION = "整谱偏离"

ProgressCallback = Callable[[str, int, int], None]


@dataclass(frozen=True)
class AnalysisFolder:
    """一个待分析的来源文件夹；source_dir 指向实际读取的光谱目录。"""

    folder_key: str
    date_name: str
    folder_name: str
    source_kind: str
    source_dir: Path
    label: str
    genus: str
    file_names: tuple[str, ...]

    @property
    def n_samples(self) -> int:
        return len(self.file_names)


@dataclass
class SampleReport:
    """单条光谱在夹内的子簇归属与到质心距离。"""

    sample_id: str
    folder_key: str
    date_name: str
    folder_name: str
    source_kind: str
    label: str
    genus: str
    file_name: str
    features: np.ndarray
    cluster: str = "majority"
    distance_to_centroid: float = float("nan")
    auto_candidate: bool = False
    reason: str = ""
    robust_z: float | None = None
    peak_wn: float | None = None
    peak_delta: float | None = None
    peer_name: str = ""
    source_version: tuple[Path, int, int, int] | None = None


@dataclass
class FolderReport:
    """单个入选夹的二聚类统计与逐谱复核结果。"""

    folder_key: str
    date_name: str
    folder_name: str
    source_kind: str
    label: str
    genus: str
    n_samples: int
    dispersion: float
    dispersion_trimmed: float
    dispersion_ratio: float
    minority_count: int
    minority_fraction: float
    cluster_separation: float | None
    source_names: tuple[str, ...]
    bands: tuple[tuple[float, float, float], ...] = ()
    majority_mean: np.ndarray | None = None
    majority_low: np.ndarray | None = None
    majority_high: np.ndarray | None = None
    samples: tuple[SampleReport, ...] = field(default_factory=tuple)

    @property
    def auto_candidate_count(self) -> int:
        return int(sum(1 for sample in self.samples if sample.auto_candidate))


@dataclass(frozen=True)
class HeterogeneityReport:
    """全库分析结果；只保留有候选或需复核的文件夹。"""

    folders: tuple[FolderReport, ...]
    generated_at: str
    errors: tuple[str, ...] = ()
    scanned_folders: int = 0
    scanned_samples: int = 0
    feature_axis: np.ndarray = field(default_factory=lambda: expected_wavenumbers(INPUT_CONFIG))

    @property
    def folders_by_key(self) -> dict[str, FolderReport]:
        return {folder.folder_key: folder for folder in self.folders}

    @property
    def samples_by_id(self) -> dict[str, SampleReport]:
        return {
            sample.sample_id: sample
            for folder in self.folders
            for sample in folder.samples
        }

    def folder_records(self) -> list[dict[str, object]]:
        return [
            {
                "folder_key": folder.folder_key,
                "label": folder.label,
                "genus": folder.genus,
                "source_kind": folder.source_kind,
                "n_samples": folder.n_samples,
                "minority_count": folder.minority_count,
                "minority_fraction": folder.minority_fraction,
                "cluster_separation": folder.cluster_separation,
                "dispersion": folder.dispersion,
                "dispersion_ratio": folder.dispersion_ratio,
                "auto_candidate_count": folder.auto_candidate_count,
            }
            for folder in self.folders
        ]

    def sample_records(self) -> list[dict[str, object]]:
        return [
            {
                "sample_id": sample.sample_id,
                "folder_key": sample.folder_key,
                "date_name": sample.date_name,
                "folder_name": sample.folder_name,
                "source_kind": sample.source_kind,
                "label": sample.label,
                "genus": sample.genus,
                "file_name": sample.file_name,
                "cluster": sample.cluster,
                "distance_to_centroid": sample.distance_to_centroid,
                "auto_candidate": sample.auto_candidate,
                "reason": sample.reason,
                "robust_z": sample.robust_z,
                "peak_wn": sample.peak_wn,
                "peak_delta": sample.peak_delta,
                "peer_name": sample.peer_name,
            }
            for folder in self.folders
            for sample in folder.samples
        ]


def _parse_date(folder_name: str) -> str:
    match = re.search(r"(\d{8})", str(folder_name))
    return match.group(1) if match else ""


def _collect_arc_files(folder: Path) -> tuple[str, ...]:
    return tuple(
        sorted(
            (path.name for path in iter_arc_data_paths(folder)),
            key=build_natural_key,
        )
    )


def scan_analysis_folders(
    shift_root: Path | str,
    supplement_root: Path | str | None,
    mapping: DatasetMapping,
    date_names: tuple[str, ...] | list[str] | set[str] | None = None,
    cosmic_folder_keys: set[str] | None = None,
) -> list[AnalysisFolder]:
    """扫描 shift_data 及可选补充目录，生成待分析文件夹清单。

    ``cosmic_folder_keys`` 用于排除 shift_data 中残留的、cosmic 已不存在的文件夹。
    """
    shift = Path(shift_root).resolve()
    supplement = None if supplement_root is None else Path(supplement_root).resolve()
    prefix_to_genus = mapping.prefix_to_group()
    selected_dates = None if date_names is None else {str(name) for name in date_names}
    folders: list[AnalysisFolder] = []

    if shift.is_dir():
        for date_dir in sorted(
            (
                path
                for path in shift.iterdir()
                if path.is_dir() and path.name.isdigit() and len(path.name) == 8
            ),
            key=lambda path: build_natural_key(path.name),
        ):
            if selected_dates is not None and date_dir.name not in selected_dates:
                continue
            for folder_dir in sorted(
                (path for path in date_dir.iterdir() if path.is_dir()),
                key=lambda path: build_natural_key(path.name),
            ):
                if folder_dir.name in SPECIAL_FOLDER_NAMES or folder_dir.name.startswith("."):
                    continue
                files = _collect_arc_files(folder_dir)
                if not files:
                    continue
                label = parse_folder_prefix(folder_dir.name, uppercase_enable=True)
                genus = prefix_to_genus.get(label)
                if genus is None:
                    raise ValueError(f"shift 前缀没有属映射：{label}（{folder_dir}）")
                folder_key = f"{date_dir.name}/{folder_dir.name}"
                if cosmic_folder_keys is not None and folder_key not in cosmic_folder_keys:
                    continue
                folders.append(
                    AnalysisFolder(
                        folder_key=folder_key,
                        date_name=date_dir.name,
                        folder_name=folder_dir.name,
                        source_kind=COSMIC_SOURCE,
                        source_dir=folder_dir,
                        label=label,
                        genus=genus,
                        file_names=files,
                    )
                )

    if supplement is not None and supplement.is_dir():
        for folder_dir in sorted(
            (
                path
                for path in supplement.iterdir()
                if is_supplement_source_dir(path)
            ),
            key=lambda path: build_natural_key(path.name),
        ):
            nested = [
                path
                for path in iter_arc_data_paths(folder_dir, recursive=True)
                if path.parent != folder_dir
            ]
            if nested:
                raise ValueError(f"补充文件夹只支持单层光谱：{folder_dir}")
            files = _collect_arc_files(folder_dir)
            if not files:
                continue
            label = parse_folder_prefix(folder_dir.name, uppercase_enable=True)
            genus = prefix_to_genus.get(label)
            if genus is None:
                raise ValueError(f"补充前缀没有属映射：{label}（{folder_dir}）")
            date_name = _parse_date(folder_dir.name) or EXTRA_SOURCE_PREFIX
            folders.append(
                AnalysisFolder(
                    folder_key=f"{EXTRA_SOURCE_PREFIX}/{folder_dir.name}",
                    date_name=date_name,
                    folder_name=folder_dir.name,
                    source_kind=EXTRA_SOURCE,
                    source_dir=folder_dir,
                    label=label,
                    genus=genus,
                    file_names=files,
                )
            )
    return folders


@lru_cache(maxsize=8)
def _sample_input(input_config: InputConfig):
    axis = build_wn_ref(input_config.cut_min, input_config.cut_max, input_config.target_points)
    return build_input_spec(input_config), build_preprocess_kwargs(input_config, BUILD_CONFIG, axis)


def preprocess_sample(path: Path, input_config: InputConfig = INPUT_CONFIG) -> np.ndarray | None:
    """按训练同一链路得到 SNV 特征；无效光谱返回 None。"""
    wavenumbers, intensities = read_arc_data(path)
    spec, options = _sample_input(input_config)
    axis, corrected = preprocess_single_spectrum(
        wavenumbers,
        intensities,
        **options,
    )
    if axis is None or corrected is None:
        return None
    smooth = np.concatenate([
        smooth_valid_bands(corrected[start:stop], spec.smooth_window)
        for start, stop in spec.segment_bounds
    ])
    return normalize_spectrum(smooth, "snv").astype(np.float32)


def spectrum_version(path: Path) -> tuple[Path, int, int, int]:
    """特征复用及归档前校验共用同一文件标识。"""
    stat = path.stat()
    return path, stat.st_mtime_ns, stat.st_size, stat.st_ino


@lru_cache(maxsize=16384)
def _cached_features(version: tuple[Path, int, int, int], input_config: InputConfig) -> np.ndarray:
    """只缓存成功的只读特征，文件替换、修改或输入规格变化时重算。"""
    features = preprocess_sample(version[0], input_config)
    if features is None or not np.isfinite(features).all() or not features.any():
        raise ValueError("预处理后没有有效数据")
    features.setflags(write=False)
    return features


def _build_samples(
    folders: list[AnalysisFolder],
    progress_callback: ProgressCallback | None,
    input_config: InputConfig,
) -> tuple[list[SampleReport], list[str]]:
    jobs = [
        (folder, file_name)
        for folder in folders
        for file_name in folder.file_names
    ]
    samples: list[SampleReport] = []
    errors: list[str] = []
    for index, (folder, file_name) in enumerate(jobs):
        if progress_callback is not None and index % 100 == 0:
            progress_callback("预处理光谱", index, len(jobs))
        path = folder.source_dir / file_name
        try:
            version = spectrum_version(path)
            features = _cached_features(version, input_config)
        except (OSError, ValueError, RuntimeError, TypeError) as error:
            errors.append(f"{path}: {error}")
            continue
        samples.append(
            SampleReport(
                sample_id=f"{folder.folder_key}/{file_name}",
                folder_key=folder.folder_key,
                date_name=folder.date_name,
                folder_name=folder.folder_name,
                source_kind=folder.source_kind,
                label=folder.label,
                genus=folder.genus,
                file_name=file_name,
                features=features,
                source_version=version,
            )
        )
    if progress_callback is not None:
        progress_callback("预处理光谱", len(jobs), len(jobs))
    return samples, errors


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.where(norms > 0, norms, 1.0)


def _split_clusters(
    pairwise: np.ndarray,
    distance_to_centroid: np.ndarray,
) -> np.ndarray:
    """average-linkage 二聚类；退化时全部标记为同一簇。"""
    count = pairwise.shape[0]
    if count < N_CLUSTERS * MIN_CLUSTER_SIZE:
        return np.zeros(count, dtype=np.int64)
    linkage_matrix = linkage(squareform(pairwise, checks=False), method="average")
    raw_labels = fcluster(linkage_matrix, t=N_CLUSTERS, criterion="maxclust")
    counts = np.bincount(raw_labels)
    effective = counts[counts > 0]
    if effective.size < N_CLUSTERS or int(effective.min()) < MIN_CLUSTER_SIZE:
        return np.zeros(count, dtype=np.int64)
    mean_distances = {
        int(label): float(distance_to_centroid[raw_labels == label].mean())
        for label in np.unique(raw_labels)
    }
    minority_raw = min(
        mean_distances,
        key=lambda label: (
            int((raw_labels == label).sum()),
            -mean_distances[label],
        ),
    )
    return (raw_labels == minority_raw).astype(np.int64)


def _merge_top_bands(
    top_index: np.ndarray,
    axis: np.ndarray,
    difference: np.ndarray,
    segment_bounds: tuple[tuple[int, int], ...],
) -> tuple[tuple[float, float, float], ...]:
    ordered = np.sort(top_index)
    groups: list[tuple[int, int]] = []
    start = previous = int(ordered[0])
    for current in ordered[1:]:
        current = int(current)
        if current - previous <= BAND_MERGE_GAP and any(
            low <= previous <= current < high for low, high in segment_bounds
        ):
            previous = current
            continue
        groups.append((start, previous))
        start = previous = current
    groups.append((start, previous))
    bands = [
        (
            float(axis[low]),
            float(axis[high]),
            float(difference[low : high + 1].mean()),
        )
        for low, high in groups
    ]
    bands.sort(key=lambda item: -abs(item[2]))
    return tuple(bands[:TOP_BANDS])


def _is_minority_subcluster(
    minority_count: int,
    minority_fraction: float,
    dispersion_ratio: float,
    cluster_separation: float,
) -> bool:
    """少数簇占比或离散度比达标，且质心确实分开时才成立。"""
    if minority_count == 0:
        return False
    if not (
        minority_fraction <= MINORITY_FRACTION_SPLIT
        or dispersion_ratio <= SUBCLUSTER_RATIO_SPLIT
    ):
        return False
    return math.isfinite(cluster_separation) and cluster_separation >= AUTO_MIN_SEPARATION


def _review_spectra(
    samples: list[SampleReport],
    features: np.ndarray,
    pairwise: np.ndarray,
    axis: np.ndarray,
    segment_bounds: tuple[tuple[int, int], ...],
) -> None:
    """补充单谱、成对与局部异峰判定；所有命中的异常谱都会默认勾选。"""
    if len(samples) < MIN_REVIEW_SAMPLES:
        return
    reference = np.median(features, axis=0)
    residual = features - reference
    distances = 1.0 - _normalize_rows(features) @ _normalize_rows(reference[None, :])[0]
    median = np.median(distances)
    scale = max(1.4826 * np.median(np.abs(distances - median)), 1e-6)
    scores = (distances - median) / scale
    peaks = np.argmax(np.abs(residual), axis=1)
    cells: dict[tuple[str, str], list[int]] = {}
    for i, sample in enumerate(samples):
        cell = parse_training_source(sample.file_name)
        cells.setdefault(cell, []).append(i)
        peak = peaks[i]
        sample.peak_wn = float(axis[peak])
        sample.peak_delta = float(residual[i, peak])
        sample.robust_z = float(scores[i])
        if distances[i] >= 0.05 and scores[i] >= 8 and not sample.reason:
            sample.reason = SPECTRUM_DEVIATION

    for indices in cells.values():
        if len(indices) != 2:
            continue
        left, right = indices
        samples[left].peer_name = samples[right].file_name
        samples[right].peer_name = samples[left].file_name
        if (
            pairwise[left, right] <= 0.03
            and min(scores[indices]) >= 5
            and min(distances[indices]) >= 0.05
        ):
            if not any(samples[i].reason == VERDICT_MINORITY for i in indices):
                for i in indices:
                    samples[i].reason = PAIR_DEVIATION
            continue
        for i, j in ((left, right), (right, left)):
            sample = samples[i]
            if scores[i] < 2.5 or distances[i] < 0.01 or scores[j] > 3 or distances[j] > 0.6 * distances[i]:
                continue
            peak = peaks[i]
            amplitude = abs(residual[i, peak])
            if amplitude < 1.7 or abs(residual[j, peak]) > amplitude / 4:
                continue
            # 限制到异常峰所在有效段，避免把坏段两侧的起伏合并成一个峰。
            start, stop = next((a, b) for a, b in segment_bounds if a <= peak < b)
            window = np.abs(axis[start:stop] - axis[peak]) <= 14
            energy = np.square(residual[i])
            fraction = energy[start:stop][window].sum() / energy.sum()
            # 残差集中在一处时，单个窄峰也可能只造成很小的整谱距离。
            strong_peak = scores[i] >= 4 and distances[i] >= 0.025 and amplitude >= 2
            if fraction >= 0.40 or (strong_peak and fraction >= 0.25):
                sample.reason = LOCAL_PEAK


def _analyze_folder_structure(
    folder: AnalysisFolder,
    samples: list[SampleReport],
    feature_axis: np.ndarray,
    segment_bounds: tuple[tuple[int, int], ...],
) -> FolderReport | None:
    """保留独立的子簇判定，补充单谱和成对复核，合并同一条谱的提示。"""
    if len(samples) < MIN_FOLDER_SAMPLES:
        return None

    features = np.vstack([sample.features for sample in samples]).astype(np.float64)
    count = features.shape[0]
    normalized = _normalize_rows(features)
    pairwise = np.clip(1.0 - normalized @ normalized.T, 0.0, None)
    np.fill_diagonal(pairwise, 0.0)
    upper = pairwise[np.triu_indices(count, k=1)]
    dispersion = float(upper.mean()) if upper.size else 0.0

    centroid = features.mean(axis=0)
    centroid_unit = centroid / max(float(np.linalg.norm(centroid)), 1e-12)
    distance_to_centroid = 1.0 - normalized @ centroid_unit
    keep_count = max(int(np.ceil(0.9 * count)), 3)
    keep_index = np.argsort(distance_to_centroid)[:keep_count]
    trimmed = pairwise[np.ix_(keep_index, keep_index)]
    trimmed_upper = trimmed[np.triu_indices(keep_count, k=1)]
    dispersion_trimmed = float(trimmed_upper.mean()) if trimmed_upper.size else dispersion
    dispersion_ratio = (
        dispersion_trimmed / dispersion if dispersion > 0 else 1.0
    )

    labels = _split_clusters(pairwise, distance_to_centroid)
    minority_count = int(labels.sum())
    minority_fraction = minority_count / count
    cluster_separation = None
    bands = ()
    if minority_count:
        majority = features[labels == 0].mean(axis=0)
        minority = features[labels == 1].mean(axis=0)
        a, b = _normalize_rows(np.stack([majority, minority]))
        cluster_separation = float(1 - a @ b)
        if _is_minority_subcluster(minority_count, minority_fraction, dispersion_ratio, cluster_separation):
            difference = minority - majority
            top_index = np.argsort(-np.abs(difference))[: max(TOP_BANDS * 3, 12)]
            bands = _merge_top_bands(top_index, feature_axis, difference, segment_bounds)
            for i in np.flatnonzero(labels):
                samples[i].reason = VERDICT_MINORITY

    for i, sample in enumerate(samples):
        sample.cluster = "minority" if labels[i] else "majority"
        sample.distance_to_centroid = float(distance_to_centroid[i])
    _review_spectra(samples, features, pairwise, feature_axis, segment_bounds)
    for sample in samples:
        sample.auto_candidate = bool(sample.reason)
    normal = np.array([not sample.reason for sample in samples])
    if normal.all():
        return None
    reference = features[normal] if normal.sum() >= MIN_CLUSTER_SIZE else features[labels == 0]
    return FolderReport(
        folder_key=folder.folder_key,
        date_name=folder.date_name,
        folder_name=folder.folder_name,
        source_kind=folder.source_kind,
        label=folder.label,
        genus=folder.genus,
        n_samples=count,
        dispersion=dispersion,
        dispersion_trimmed=dispersion_trimmed,
        dispersion_ratio=dispersion_ratio,
        minority_count=minority_count,
        minority_fraction=minority_fraction,
        cluster_separation=cluster_separation,
        source_names=folder.file_names,
        bands=bands,
        majority_mean=reference.mean(axis=0),
        majority_low=np.percentile(reference, 25, axis=0),
        majority_high=np.percentile(reference, 75, axis=0),
        samples=tuple(samples),
    )


def analyze_library(
    shift_root: Path | str,
    supplement_root: Path | str | None,
    mapping: DatasetMapping,
    *,
    date_names: tuple[str, ...] | list[str] | set[str] | None = None,
    cosmic_folder_keys: set[str] | None = None,
    progress_callback: ProgressCallback | None = None,
    input_config: InputConfig = INPUT_CONFIG,
) -> HeterogeneityReport:
    """扫描并分析全库，区分实际扫描量与入选文件夹。"""
    if progress_callback is not None:
        progress_callback("扫描来源文件夹", 0, 1)
    folders = scan_analysis_folders(
        shift_root,
        supplement_root,
        mapping,
        date_names,
        cosmic_folder_keys,
    )
    if progress_callback is not None:
        progress_callback("扫描来源文件夹", 1, 1)
    feature_axis = expected_wavenumbers(input_config)
    spec, _ = _sample_input(input_config)
    samples, errors = _build_samples(folders, progress_callback, input_config)

    samples_by_folder: dict[str, list[SampleReport]] = {}
    for sample in samples:
        samples_by_folder.setdefault(sample.folder_key, []).append(sample)
    folder_reports: list[FolderReport] = []
    total = len(folders)
    for index, folder in enumerate(folders, start=1):
        report = _analyze_folder_structure(
            folder,
            samples_by_folder.get(folder.folder_key, []),
            feature_axis,
            spec.segment_bounds,
        )
        if report is not None:
            folder_reports.append(report)
        if progress_callback is not None:
            progress_callback("分析夹内结构", index, total)

    return HeterogeneityReport(
        folders=tuple(folder_reports),
        generated_at=datetime.now(timezone.utc).isoformat(),
        errors=tuple(errors),
        scanned_folders=len(folders),
        scanned_samples=len(samples) + len(errors),
        feature_axis=feature_axis,
    )


__all__ = [
    "AnalysisFolder",
    "EXTRA_SOURCE",
    "EXTRA_SOURCE_PREFIX",
    "FolderReport",
    "HeterogeneityReport",
    "MIN_FOLDER_SAMPLES",
    "SampleReport",
    "analyze_library",
    "preprocess_sample",
    "scan_analysis_folders",
    "spectrum_version",
]

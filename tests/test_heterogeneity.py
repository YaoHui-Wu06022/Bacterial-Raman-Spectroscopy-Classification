"""夹内异常筛查，构造单次异峰、同 cell 双谱与正常重复测量。"""

import numpy as np

from ramanv2.data import heterogeneity


def _analyze(tmp_path, anomalies, *, paired=True):
    axis = np.arange(400., 1400.)
    rng = np.random.default_rng(17)
    base = np.sin(axis / 17) + np.cos(axis / 31)
    spectra = base + rng.normal(0, 0.045, (30, len(axis)))
    for index, deviation in anomalies.items():
        spectra[index] += deviation
    spectra = (spectra - spectra.mean(1, keepdims=True)) / spectra.std(1, keepdims=True)
    names = tuple(
        f"cell{i // 2}_Area01_{i % 2:03}_cos.arc_data" if paired else f"spectrum{i}.arc_data"
        for i in range(len(spectra))
    )
    folder = heterogeneity.AnalysisFolder("20240101/A01", "20240101", "A01", "cosmic", tmp_path, "A", "G", names)
    samples = [
        heterogeneity.SampleReport(f"{folder.folder_key}/{name}", folder.folder_key,
                                   folder.date_name, "A01", "cosmic", "A", "G", name, values)
        for name, values in zip(names, spectra)
    ]
    return heterogeneity._analyze_folder_structure(folder, samples, axis, ((0, len(axis)),))


def test_local_peak_requires_normal_repeat_and_is_not_a_cluster(tmp_path):
    bump = 3.6 * np.exp(-0.5 * ((np.arange(1000) - 400) / 4) ** 2)
    report = _analyze(tmp_path, {0: bump})
    assert report is not None and report.auto_candidate_count == 1
    assert report.samples[0].reason == "局部异峰"
    assert report.minority_count == 0
    assert _analyze(tmp_path, {0: bump}, paired=False) is None
    shared = _analyze(tmp_path, {0: bump, 1: bump})
    assert shared is None or not shared.auto_candidate_count


def test_auto_selects_all_detected_anomalies_and_ignores_normal_folder(tmp_path):
    offset = 0.65 * np.cos(np.arange(1000) / 5)
    single = _analyze(tmp_path, {2: offset}, paired=False)
    assert single is not None and single.auto_candidate_count == 1
    assert single.samples[2].reason == "整谱偏离"
    two_unpaired = _analyze(tmp_path, {2: offset, 5: offset}, paired=False)
    assert two_unpaired is not None and two_unpaired.auto_candidate_count == 2
    assert [s.reason for s in two_unpaired.samples if s.reason] == ["整谱偏离"] * 2
    pair = _analyze(tmp_path, {2: offset, 3: offset})
    assert pair is not None and pair.auto_candidate_count == 2
    assert [s.reason for s in pair.samples if s.reason] == ["成对偏离"] * 2
    moderate = _analyze(tmp_path, {2: offset * 0.8, 3: offset * 0.8})
    assert moderate is not None and moderate.auto_candidate_count == 2
    assert [s.reason for s in moderate.samples if s.reason] == ["成对偏离"] * 2
    cluster = _analyze(tmp_path, {i: offset for i in range(3)})
    assert cluster is not None and cluster.minority_count == 3 and cluster.auto_candidate_count == 3
    assert all(s.reason == "少数样本子簇" and s.auto_candidate for s in cluster.samples[:3])
    assert _analyze(tmp_path, {}) is None


def test_concentrated_peak_with_small_whole_spectrum_distance(tmp_path):
    bump = 1.95 * np.exp(-0.5 * ((np.arange(1000) - 400) / 4) ** 2)
    report = _analyze(tmp_path, {0: bump})
    assert report is not None and report.auto_candidate_count == 1
    assert report.samples[0].reason == "局部异峰"
    assert _analyze(tmp_path, {0: bump, 1: bump}) is None

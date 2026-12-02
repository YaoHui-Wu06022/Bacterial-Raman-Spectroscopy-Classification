"""全量构建、日期同步与来源调整共用的 init 报告统计。"""

from __future__ import annotations

from ramanv2.common.paths import build_natural_key


def update_init_report_counts(
    report: dict,
    init_files: int,
    *,
    source_files: int | None = None,
    include_empty_test_folders: bool = False,
) -> None:
    """从同一份测试分流清单派生公开计数字段，保留历史报告格式。"""
    exports = report.get("test_exports", [])
    test_files = sum(int(entry["file_count"]) for entry in exports)
    test_folders = sorted({
        entry["target"] for entry in exports if include_empty_test_folders or int(entry["file_count"]) > 0
    }, key=build_natural_key)
    output_files = init_files + test_files
    source_files = output_files if source_files is None else source_files
    report.update(
        source_files=source_files,
        output_files=output_files,
        init_source_files=source_files - test_files,
        init_output_files=init_files,
        test_source_files=test_files,
        test_output_files=test_files,
        test_files=test_files,
        test_folders=test_folders,
        test_folder_count=len(test_folders),
        selected_test_folders=sorted({entry["source"] for entry in exports}, key=build_natural_key),
    )

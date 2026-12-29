import numpy as np

from ramanv2.data.arc_data import parse_raw_arc_data, read_raw_arc_data, write_arc_data


def test_arc_data_keeps_valid_rows_and_counts_bad_lines():
    axis, values, bad = parse_raw_arc_data("400\t-1.2e+2\r\n401\n402 1 2\n\n404 0.5")
    np.testing.assert_array_equal(axis, [400, 404])
    np.testing.assert_array_equal(values, [-120, 0.5])
    assert bad == 2
    assert parse_raw_arc_data("403 8 #")[2] == 1


def test_arc_data_preserves_precision_and_two_columns(tmp_path):
    data = np.array([[400.123456789, -0.0], [401.5, 1.234567891e-6]])
    target, reference = tmp_path / "sample.arc_data", tmp_path / "reference.txt"
    for fmt in ("%.3f", "%.8f", "%.17g"):
        np.savetxt(reference, data, fmt=[fmt, fmt])
        write_arc_data(target, *data.T, fmt=fmt)
        assert target.read_bytes() == reference.read_bytes()
        axis, values, bad = read_raw_arc_data(target)
        assert bad == 0
        np.testing.assert_array_equal(np.column_stack([axis, values]), np.loadtxt(reference))

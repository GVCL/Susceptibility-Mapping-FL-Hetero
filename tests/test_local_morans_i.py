from src.evaluation.local_morans_i import format_seconds


def test_format_seconds_sub_minute():
    assert format_seconds(12.345) == "12.35s"


def test_format_seconds_minutes():
    assert format_seconds(90.0) == "1m 30.00s"


def test_format_seconds_hours():
    assert format_seconds(3661.0) == "1h 1m 1.00s"

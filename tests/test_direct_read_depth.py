"""Host reads with several O_DIRECT pieces in flight (TF_READ_DEPTH) return the bytes one piece at a time does."""

import errno
import os
import random

import pytest

torch = pytest.importorskip("torch")

from tensorfold.cuda import direct_read  # noqa: E402


@pytest.fixture
def blob(tmp_path):
    rng = random.Random(7)
    data = bytes(rng.randrange(256) for _ in range(300_001))     # not a multiple of 4 KiB: the last span runs past EOF
    path = tmp_path / "shard.bin"
    path.write_bytes(data)
    return path, data


@pytest.mark.parametrize("depth", [1, 2, 4, 9])
def test_every_span_reads_the_same_bytes_at_any_depth(blob, monkeypatch, depth):
    path, data = blob
    monkeypatch.setattr(direct_read, "PIECE", 3 * 4096)               # one read spans many pieces
    reader = direct_read.Reader(depth=depth)
    rng = random.Random(depth)
    cases = [(0, len(data)), (13, len(data) - 13), (4096, 3 * 4096), (len(data) - 5, 5), (1, 1)]
    cases += [(o, rng.randrange(1, len(data) - o)) for o in (rng.randrange(len(data) - 1) for _ in range(40))]
    for offset, n in cases:
        got = reader.read(path, offset, n)
        assert got.numel() == n and bytes(got.numpy()) == data[offset:offset + n], (offset, n)
    if not reader.direct:
        pytest.skip("this file system refuses O_DIRECT: only the buffered fallback was checked")
    assert (reader.pool is not None) == (depth > 1)
    reader.close()
    assert reader.pool is None


def test_pieces_run_in_flight_together(blob, monkeypatch):
    """At depth 4 the pool holds up to four reads at once; the file stays open until the last one returned."""

    path, data = blob
    monkeypatch.setattr(direct_read, "PIECE", 4096)
    import threading

    live, peak, lock = [0], [0], threading.Lock()
    fill = direct_read.Reader._fill

    def slow_fill(fd, view, lo, need, p):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        try:
            threading.Event().wait(0.002)
            os.fstat(fd)                                 # still open
            return fill(fd, view, lo, need, p)
        finally:
            with lock:
                live[0] -= 1

    monkeypatch.setattr(direct_read.Reader, "_fill", staticmethod(slow_fill))
    reader = direct_read.Reader(depth=4)
    got = reader.read(path, 100, 200_000)
    assert bytes(got.numpy()) == data[100:200_100]
    if not reader.direct:
        pytest.skip("this file system refuses O_DIRECT")
    assert 2 <= peak[0] <= 4 and live[0] == 0
    reader.close()


def test_a_refusal_on_a_piece_falls_back_to_a_buffered_read(blob, monkeypatch):
    path, data = blob
    monkeypatch.setattr(direct_read, "PIECE", 4096)
    calls = [0]
    fill = direct_read.Reader._fill

    def refusing(fd, view, lo, need, p):
        calls[0] += 1
        if calls[0] == 3:
            raise OSError(errno.EINVAL, "Invalid argument")
        return fill(fd, view, lo, need, p)

    monkeypatch.setattr(direct_read.Reader, "_fill", staticmethod(refusing))
    reader = direct_read.Reader(depth=4)
    got = reader.read(path, 77, 100_000)
    assert bytes(got.numpy()) == data[77:100_077]
    assert not reader.direct or calls[0] < 3                       # refused: buffered from here on


def test_another_error_is_raised(blob, monkeypatch):
    path, _ = blob
    monkeypatch.setattr(direct_read, "PIECE", 4096)

    def failing(fd, view, lo, need, p):
        raise IOError(f"short read of {p} at {lo}")

    monkeypatch.setattr(direct_read.Reader, "_fill", staticmethod(failing))
    reader = direct_read.Reader(depth=4)
    if not reader.direct:
        pytest.skip("no O_DIRECT here")
    with pytest.raises(OSError, match="short read"):
        reader.read(path, 0, 50_000)


@pytest.mark.parametrize("raw,want", [("", direct_read.DEPTH), ("1", 1), (" 8 ", 8), ("64", 64)])
def test_read_depth_setting(monkeypatch, raw, want):
    monkeypatch.setenv("TF_READ_DEPTH", raw)
    assert direct_read.read_depth() == want


@pytest.mark.parametrize("raw", ["0", "-2", "65", "four", "2.5"])
def test_read_depth_refuses_a_bad_value(monkeypatch, raw):
    monkeypatch.setenv("TF_READ_DEPTH", raw)
    with pytest.raises(ValueError, match="TF_READ_DEPTH"):
        direct_read.read_depth()

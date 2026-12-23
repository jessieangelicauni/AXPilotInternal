import pytest
from korean_decision import files


# Memastikan file lama tidak diganti sebelum rename atomik berhasil setelah lock sementara.
def test_replace_after_transient_windows_lock(tmp_path, monkeypatch):
    source = tmp_path / "new.tmp"
    target = tmp_path / "last.pt"
    source.write_text("new")
    target.write_text("old")
    actual = files.os.replace
    calls = []
    sleeps = []

    # Meniru dua kegagalan Windows sebelum operasi sistem yang sebenarnya berhasil.
    def locked(a, b):
        calls.append(1)
        if len(calls) < 3:
            assert target.read_text() == "old"
            error = PermissionError("temporary lock")
            error.winerror = 32
            raise error
        actual(a, b)

    monkeypatch.setattr(files.os, "replace", locked)
    monkeypatch.setattr(files.time, "sleep", sleeps.append)
    files.replace_file(source, target)
    assert target.read_text() == "new"
    assert sleeps == [0.05, 0.1]


# Memastikan lock permanen tetap dilaporkan dan checkpoint lama serta file sementara tetap ada.
def test_replace_persistent_lock(tmp_path, monkeypatch):
    source = tmp_path / "new.tmp"
    target = tmp_path / "last.pt"
    source.write_text("new")
    target.write_text("old")

    # Meniru akses Windows yang selalu ditolak agar batas retry benar-benar diuji.
    def denied(a, b):
        error = PermissionError("denied")
        error.winerror = 5
        raise error

    sleeps = []
    monkeypatch.setattr(files.os, "replace", denied)
    monkeypatch.setattr(files.time, "sleep", sleeps.append)
    with pytest.raises(PermissionError):
        files.replace_file(source, target, attempts=3)
    assert target.read_text() == "old"
    assert source.read_text() == "new"
    assert len(sleeps) == 2


# Menolak retry untuk error permission yang bukan error file Windows yang dikenali.
def test_other_permission_error(monkeypatch):
    calls = []

    # Memastikan kesalahan akses biasa tidak disembunyikan oleh pengulangan.
    def denied(a, b):
        calls.append(1)
        raise PermissionError("not a Windows sharing error")

    monkeypatch.setattr(files.os, "replace", denied)
    with pytest.raises(PermissionError):
        files.replace_file("a", "b")
    assert len(calls) == 1

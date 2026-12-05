"""PID-file locks: one launcher and one live agent at a time, and recovery from a crashed holder."""

from __future__ import annotations

import os

from live import locks


def test_pidfile_lock_is_exclusive_and_recovers_from_a_crash(tmp_path):
    lock = tmp_path / "launcher.pid"
    assert locks.acquire_pidfile(lock)
    lock.write_text(str(os.getppid()))  # now held by another live process (pytest's parent)
    assert not locks.acquire_pidfile(lock)
    lock.write_text("999999999")  # a crashed launcher's leftover
    assert locks.acquire_pidfile(lock)


def test_lock_file_never_exists_without_its_pid(tmp_path):
    lock = tmp_path / "launcher.pid"
    assert locks.acquire_pidfile(lock)
    assert lock.read_text() == str(os.getpid())
    assert not list(tmp_path.glob(".*.tmp"))  # the temporary file is cleaned up


def test_launcher_adopts_the_lock_the_dashboard_wrote_for_it(tmp_path):
    lock = tmp_path / "launcher.pid"
    lock.write_text(str(os.getpid()))
    assert locks.acquire_pidfile(lock)


def test_unreadable_or_garbage_pidfiles_count_as_not_held(tmp_path):
    lock = tmp_path / "live.pid"
    assert not locks.held_by_me(lock)  # missing
    assert not locks.pid_alive(lock)
    lock.write_text("not-a-pid")
    assert not locks.held_by_me(lock)
    assert not locks.pid_alive(lock)
    assert locks.acquire_pidfile(lock)  # garbage is treated as a stale lock and replaced
    assert locks.held_by_me(lock)
    assert locks.pid_alive(lock)


def test_lock_that_keeps_reappearing_is_not_claimed(tmp_path, monkeypatch):
    lock = tmp_path / "nested" / "launcher.pid"

    def always_taken(src, dst):
        lock.write_text("999999999")  # another process recreates it each time we remove it
        raise FileExistsError(dst)

    monkeypatch.setattr(locks.os, "link", always_taken)
    assert not locks.acquire_pidfile(lock)
    assert not list(lock.parent.glob(".*.tmp"))

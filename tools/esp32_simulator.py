"""ESP32 stream simulator: replays recorded CSVs over a pseudo-serial port.

Lets you exercise the full ``--mode hardware`` path of the simulator without
needing the PCB plugged in.  Internally it opens a pseudo-terminal pair via
``pty.openpty()``; the master side is fed line-by-line from the chosen CSVs at
1 kHz pacing, and the slave side exposes a Unix device name (e.g.
``/dev/ttys013``) that the gesture simulator opens as if it were the ESP32's
USB-CDC port.

Output format matches the firmware described in
``cap-desenvolvimento.tex §Protocolo de Comunicação`` (ASCII CSV one sample per
line):

    timestamp_us,CH1,CH2,CH3,CH4
    3625,-155,-129,-182,-257
    ...

Supported only on macOS / Linux (Windows would need com0com or similar).

Examples
--------
Cycle through all 6 gestures of P1 once::

    python3 simulator/tools/esp32_simulator.py --participant P1

Loop a single gesture forever::

    python3 simulator/tools/esp32_simulator.py --participant P1 \\
        --gesture punho_fechado --loop

Play at 2× speed (compress 80 s into 40 s of wall-clock)::

    python3 simulator/tools/esp32_simulator.py --participant P1 --rate 2.0

In another terminal::

    python3 simulator/main.py --mode hardware --port /dev/ttys013 \\
        --model simulator/models/tcc_p1_svm.joblib
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import os
import select
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

GESTURES = [
    "punho_fechado", "mao_aberta", "pinca",
    "apontar", "polegar_cima", "abducao_dedos",
]
SAMPLE_RATE_HZ = 1000
# How many samples to bundle per write to the pty.  Smaller = lower latency
# distortion (each sample is timestamped right when it goes out); larger =
# fewer write syscalls.  At 1 kHz, BATCH_SAMPLES = 1 costs ~0.2% CPU on a
# modern machine — well worth the realistic latency measurement.
BATCH_SAMPLES = 1


def _set_nonblocking(fd: int) -> None:
    """Mark a file descriptor non-blocking so writes return EAGAIN instead of
    blocking forever when the pty buffer is full.
    """
    flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)


def _wait_for_buffer_drain(fd: int, *, max_wait_s: float, quiet: bool) -> bool:
    """Wait until a consumer has opened the pty slave and is actively draining.

    Strategy: stuff the master's kernel buffer to capacity with comment lines
    (parsed and discarded by :class:`HardwareSource`).  While no reader is
    attached, the buffer stays full and ``select`` reports the master as
    *not* writable.  Once the consumer attaches and starts reading, bytes
    drain and ``select`` flips to writable.

    Returns ``True`` once writable (consumer active), ``False`` on timeout.
    """
    # Push as much filler as the kernel will accept right now.  Each line is
    # interpreted by the consumer's parser as ``lines_dropped`` (no commas).
    filler_line = b"# esp32 waiting for consumer\n"
    pushed = 0
    while pushed < 32_768:  # cap at 32 KB to keep startup latency bounded
        try:
            n = os.write(fd, filler_line)
            if n <= 0:
                break
            pushed += n
        except BlockingIOError:
            break  # buffer is full → exactly what we want
        except OSError:
            return False

    deadline = time.perf_counter() + max_wait_s
    announced = False
    while time.perf_counter() < deadline:
        _, ready, _ = select.select([], [fd], [], 0.25)
        if ready:
            if announced and not quiet:
                print("  Consumer attached, starting stream.")
            return True
        if not announced and not quiet:
            print(
                "  Waiting for consumer to open the serial port "
                f"(timeout in {max_wait_s:.0f} s)…",
                flush=True,
            )
            announced = True
    return False


def _write_all(fd: int, payload: bytes, *, max_wait_s: float = 120.0) -> int:
    """Write all of ``payload`` to ``fd`` even if the pty buffer is full.

    Waits up to ``max_wait_s`` for buffer space.  Returns the number of bytes
    written (== len(payload) on success).  Raises :class:`TimeoutError` if no
    reader drains the buffer in that window — this is the natural way to
    detect that the consumer (the simulator) hasn't attached yet.
    """
    pos = 0
    deadline = time.perf_counter() + max_wait_s
    while pos < len(payload):
        try:
            n = os.write(fd, payload[pos:])
            if n <= 0:
                # Treat zero as ``would block`` for safety on some platforms.
                raise BlockingIOError(errno.EAGAIN, "no progress")
            pos += n
        except BlockingIOError:
            if time.perf_counter() > deadline:
                raise TimeoutError(
                    f"pty write blocked for >{max_wait_s:.0f}s — is the "
                    "consumer attached? (start `python3 simulator/main.py "
                    "--mode hardware --port …` in another terminal)"
                ) from None
            # Wait for the pty to accept more data
            select.select([], [fd], [], 0.1)
        except OSError as exc:
            if exc.errno in (errno.EIO, errno.EPIPE):
                # Reader disappeared (closed serial port)
                raise BrokenPipeError(
                    "consumer disconnected (pty closed)"
                ) from exc
            raise
    return pos


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--participant", default="P1",
                    help="Participant subfolder under tcc_dataset/ (default: P1)")
    ap.add_argument("--data-dir", type=str, default="",
                    help="Override tcc_dataset path (default: auto-discover)")
    ap.add_argument("--gesture", default="",
                    help=f"Single gesture to play (one of {GESTURES}). "
                         "When empty, cycles through all 6.")
    ap.add_argument("--loop", action="store_true",
                    help="Keep replaying instead of stopping at the end of the playlist")
    ap.add_argument("--rate", type=float, default=1.0,
                    help="Playback speed multiplier (1.0 = real-time, 2.0 = 2× faster)")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="Stop after this many seconds (0 = unlimited)")
    ap.add_argument("--header", action="store_true",
                    help="Send the CSV header line once at startup")
    ap.add_argument("--quiet", action="store_true",
                    help="Suppress per-second progress")
    return ap.parse_args()


def find_data_dir(args: argparse.Namespace) -> Path:
    if args.data_dir:
        candidate = Path(args.data_dir)
        if not candidate.exists():
            sys.exit(f"--data-dir not found: {candidate}")
        return candidate
    here = Path(__file__).resolve()
    candidate = here.parents[1] / "data" / "tcc_dataset"
    if not candidate.exists():
        sys.exit(f"tcc_dataset not found at {candidate}")
    return candidate


def resolve_files(args: argparse.Namespace, data_root: Path) -> list[Path]:
    p_dir = data_root / args.participant
    if not p_dir.exists():
        sys.exit(f"Participant directory not found: {p_dir}")
    if args.gesture:
        if args.gesture not in GESTURES:
            sys.exit(f"Unknown gesture {args.gesture!r}; choose one of {GESTURES}")
        files = [p_dir / f"{args.gesture}.csv"]
    else:
        files = [p_dir / f"{g}.csv" for g in GESTURES]
    missing = [f for f in files if not f.exists()]
    if missing:
        sys.exit(f"Missing CSV(s): {missing}")
    return files


def stream_file(
    master_fd: int,
    csv_path: Path,
    *,
    rate: float,
    samples_sent_at_start: int,
    deadline: float | None,
    quiet: bool,
    ts_offset_us: int = 0,
) -> tuple[int, bool, int]:
    """Stream one CSV over the pty master, batched for efficiency.

    The ``timestamp_us`` field of each emitted sample is **regenerated** to
    reflect the actual wall-clock instant of transmission rather than the
    timestamp stored in the file.  This mirrors the real ESP32, which stamps
    each ADC reading with its own monotonic clock at the moment of conversion.
    The CSV's original ``timestamp_us`` column is intentionally ignored — only
    the channel values are replayed.

    Returns ``(samples_sent_total, stopped_by_deadline, next_ts_offset_us)``.
    """
    df = pd.read_csv(csv_path)
    n = len(df)
    ch1 = df["CH1"].astype(np.int64).to_numpy()
    ch2 = df["CH2"].astype(np.int64).to_numpy()
    ch3 = df["CH3"].astype(np.int64).to_numpy()
    ch4 = df["CH4"].astype(np.int64).to_numpy()

    samples_per_batch = BATCH_SAMPLES
    sample_period_s = (1.0 / SAMPLE_RATE_HZ) / rate
    ts_step_us = int(1_000_000 / SAMPLE_RATE_HZ)  # 1000 us per sample @ 1 kHz

    samples_sent = samples_sent_at_start
    cursor = 0
    file_start = time.perf_counter()
    # Anchor for the emitted timestamps: ``ts = ts_offset_us`` at file_start,
    # advancing by ts_step_us per sample.  We rebuild the timestamp from the
    # actual ``perf_counter`` at write time (not from the loop counter) so the
    # consumer measures realistic capture→prediction latency, even if the OS
    # scheduler delays a write by a few hundred microseconds.

    while cursor < n:
        if deadline is not None and time.perf_counter() >= deadline:
            return samples_sent, True, ts_offset_us + cursor * ts_step_us

        next_cursor = min(cursor + samples_per_batch, n)

        # Pace: sleep until the target send time for THIS sample.  Targeting
        # the per-sample instant (not per-batch) keeps the inter-sample gap at
        # 1 ms and prevents the consumer from receiving "future" timestamps.
        target_t = file_start + (cursor / SAMPLE_RATE_HZ) / rate
        now = time.perf_counter()
        slack = target_t - now
        if slack > 0:
            time.sleep(slack)

        # Stamp the line with the *actual* wall-clock instant of transmission,
        # converted back to the ESP32-style monotonic microsecond counter.
        now_after_sleep = time.perf_counter()
        elapsed_us = int((now_after_sleep - file_start) * 1_000_000)
        lines = [
            f"{ts_offset_us + elapsed_us + (i - cursor) * ts_step_us},"
            f"{ch1[i]},{ch2[i]},{ch3[i]},{ch4[i]}\n"
            for i in range(cursor, next_cursor)
        ]
        payload = "".join(lines).encode()

        try:
            _write_all(master_fd, payload, max_wait_s=120.0)
        except TimeoutError as exc:
            if not quiet:
                print(f"\n[esp32_sim] {exc}")
            return samples_sent, True, ts_offset_us + cursor * ts_step_us
        except BrokenPipeError as exc:
            if not quiet:
                print(f"\n[esp32_sim] {exc}")
            return samples_sent, True, ts_offset_us + cursor * ts_step_us
        except OSError as exc:
            if not quiet:
                print(f"\n[esp32_sim] pty error: {exc}")
            return samples_sent, True, ts_offset_us + cursor * ts_step_us

        samples_sent += (next_cursor - cursor)
        cursor = next_cursor

        if not quiet and samples_sent % SAMPLE_RATE_HZ < samples_per_batch:
            elapsed = time.perf_counter() - file_start
            print(
                f"\r  [{csv_path.stem:18s}] "
                f"{cursor:6d}/{n} samples  "
                f"({cursor / max(elapsed, 1e-9):.0f} Hz effective, "
                f"{elapsed:5.1f} s elapsed)",
                end="",
                flush=True,
            )

    elapsed_total_us = int((time.perf_counter() - file_start) * 1_000_000)
    if not quiet:
        print(
            f"\r  [{csv_path.stem:18s}] {n:6d}/{n} samples sent "
            f"({elapsed_total_us / 1e6:5.1f} s) ✓",
        )

    return samples_sent, False, ts_offset_us + elapsed_total_us


def main() -> None:
    if sys.platform.startswith("win"):
        sys.exit("This simulator uses POSIX ptys; not supported on Windows.")
    try:
        import pty
    except ImportError:
        sys.exit("`pty` module unavailable on this platform.")

    args = parse_args()
    data_root = find_data_dir(args)
    files = resolve_files(args, data_root)

    master_fd, slave_fd = pty.openpty()
    # We don't need slave_fd in this process; the simulator opens it by name.
    # Keep it open so the slave doesn't auto-close on some kernels.
    slave_name = os.ttyname(slave_fd)
    # Master writes must not deadlock when no reader is attached yet — set
    # non-blocking and rely on :func:`_write_all` to retry until the simulator
    # opens the slave port.
    _set_nonblocking(master_fd)

    print("=" * 68)
    print("ESP32 stream simulator ready")
    print("=" * 68)
    print(f"  Serial port (slave): {slave_name}")
    print(f"  Participant:         {args.participant}")
    print(f"  Files queued:        {[f.stem for f in files]}")
    print(f"  Playback rate:       {args.rate}× (nominal 1 kHz)")
    if args.duration > 0:
        print(f"  Max duration:        {args.duration:.1f} s")
    if args.loop:
        print(f"  Loop:                YES (until Ctrl+C)")
    print()
    print("In another terminal, run the simulator with the pretty-printed port:")
    print()
    print(f"  python3 simulator/main.py \\")
    print(f"      --mode hardware --port {slave_name} \\")
    print(f"      --model simulator/models/tcc_{args.participant.lower()}_svm.joblib")
    print()
    print("Streaming will begin when the consumer opens the port (Ctrl+C to stop).")
    print("=" * 68, flush=True)

    if not _wait_for_buffer_drain(master_fd, max_wait_s=300.0, quiet=args.quiet):
        print("[esp32_sim] No consumer attached within 5 min; exiting.")
        return

    if args.header:
        try:
            _write_all(master_fd, b"timestamp_us,CH1,CH2,CH3,CH4\n", max_wait_s=120.0)
        except (TimeoutError, BrokenPipeError, OSError) as exc:
            print(f"[esp32_sim] could not write header: {exc}")
            return

    deadline = None if args.duration <= 0 else (time.perf_counter() + args.duration)
    samples_sent = 0
    playlist_loops = 0
    # Monotonic timestamp counter, mirroring the ESP32's clock since boot.
    # Starts at 0 and is propagated across files / loop iterations so the
    # consumer sees a strictly increasing timestamp_us throughout the session.
    ts_offset_us = 0

    try:
        while True:
            for f in files:
                samples_sent, stopped, ts_offset_us = stream_file(
                    master_fd, f, rate=args.rate,
                    samples_sent_at_start=samples_sent,
                    deadline=deadline, quiet=args.quiet,
                    ts_offset_us=ts_offset_us,
                )
                if stopped:
                    print(f"\nStopped after {samples_sent} samples.")
                    return
            playlist_loops += 1
            if not args.loop:
                print(f"\nPlaylist finished after {samples_sent} samples.")
                return
            if not args.quiet:
                print(f"  Loop {playlist_loops} complete; restarting…")
    except KeyboardInterrupt:
        print(f"\nInterrupted after {samples_sent} samples.")
    finally:
        try:
            os.close(master_fd)
        except OSError:
            pass
        try:
            os.close(slave_fd)
        except OSError:
            pass


if __name__ == "__main__":
    main()

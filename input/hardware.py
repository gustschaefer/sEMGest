"""USB-serial input source for the ESP32-S3 hardware (own dataset, 4ch @ 1 kHz).

Protocol expected from the firmware (ASCII CSV, one sample per line):

    timestamp_us,CH1,CH2,CH3,CH4
    3625,-155,-129,-182,-257
    4625,-358,-290,-364,-421
    ...

Header rows and any non-numeric lines are silently dropped, which lets the
firmware emit boot banners or human-readable status without breaking the
parser.  Serial reads happen on a background thread so the main GUI loop can
poll :meth:`read` without ever blocking on I/O.
"""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from simulator.input.base import InputSource


# Common USB-CDC vendor IDs encountered with ESP32 dev boards.  ``0x303A`` is
# the Espressif native USB-CDC; the others are the popular external UART
# bridges (Silicon Labs CP210x, WCH CH340, FTDI FT232, Prolific PL2303).
_PROBABLE_VIDS = {0x303A, 0x10C4, 0x1A86, 0x0403, 0x067B}


def autodetect_port() -> str | None:
    """Best-effort guess of the ESP32 serial port; returns None when unsure."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return None

    by_vid: list[str] = []
    by_name: list[str] = []
    for port in list_ports.comports():
        vid = getattr(port, "vid", None)
        if vid is not None and vid in _PROBABLE_VIDS:
            by_vid.append(port.device)
            continue
        name = port.device or ""
        if any(tag in name for tag in ("usbserial", "usbmodem", "ttyUSB", "ttyACM")):
            by_name.append(port.device)

    # VID match is more reliable than name guessing.
    return (by_vid + by_name)[0] if (by_vid or by_name) else None


class HardwareSource(InputSource):
    """Reads CSV-formatted EMG samples from a USB-serial device.

    Sample lines arrive one per millisecond (1 kHz).  Samples are accumulated
    in a bounded thread-safe queue until :meth:`read` drains them, returning a
    ``(n_channels, n_samples)`` array compatible with the pipeline contract.
    """

    def __init__(
        self,
        port: str,
        baud: int = 115200,
        n_channels: int = 4,
        sample_rate: int = 1000,
        read_timeout_s: float = 0.05,
        max_line_bytes: int = 256,
        buffer_seconds: float = 5.0,
    ):
        self.port = port
        self.baud = baud
        self.n_channels = n_channels
        self.sample_rate = sample_rate
        self.read_timeout_s = read_timeout_s
        self.max_line_bytes = max_line_bytes

        self._serial = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._samples: deque[np.ndarray] = deque(
            maxlen=max(int(sample_rate * buffer_seconds), 1024),
        )
        self._stats = {
            "lines_received":  0,
            "samples_parsed":  0,
            "lines_dropped":   0,
            "buffer_overruns": 0,
        }
        self._active = False
        self._last_timestamp_us: int | None = None
        # Clock-offset calibration between the host's perf_counter and the
        # ESP32's timestamp_us. Set on the first parsed sample.
        # host_time_of_capture(esp_us) = _host_t0 + (esp_us - _esp_t0) * 1e-6
        self._host_t0: float | None = None
        self._esp_t0: int | None = None

    # ------------------------------------------------------------------
    # InputSource interface
    # ------------------------------------------------------------------
    def start(self):
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError(
                "pyserial is required for --mode hardware (pip install pyserial)"
            ) from exc

        try:
            self._serial = serial.Serial(
                port=self.port, baudrate=self.baud,
                timeout=self.read_timeout_s,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to open serial port {self.port!r}: {exc}") from exc

        # Drop any boot banner or partial line that may already be queued
        try:
            self._serial.reset_input_buffer()
        except Exception:
            pass

        self._active = True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._reader_loop, daemon=True, name="HardwareSource",
        )
        self._thread.start()

    def read(self) -> np.ndarray | None:
        """Drain the queue and return ``(n_channels, n_samples)`` or None."""
        with self._lock:
            if not self._samples:
                return None
            samples = list(self._samples)
            self._samples.clear()
        # Each item shape (n_channels,); stack columns -> (n_channels, n_samples)
        return np.stack(samples, axis=1)

    def stop(self):
        self._active = False
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None

    @property
    def is_active(self) -> bool:
        return self._active

    # ------------------------------------------------------------------
    # Background reader
    # ------------------------------------------------------------------
    def _reader_loop(self):
        try:
            import serial as _serial
        except ImportError:
            return  # already guarded in start(), but be safe

        line_buf = bytearray()
        while not self._stop_event.is_set():
            try:
                n_avail = self._serial.in_waiting
                chunk = self._serial.read(n_avail if n_avail > 0 else 1)
            except _serial.SerialException as exc:
                print(f"[HardwareSource] serial error: {exc}")
                break
            except Exception as exc:
                # Transient read errors: log once and keep going
                print(f"[HardwareSource] read error: {exc}")
                continue

            if not chunk:
                continue

            line_buf.extend(chunk)
            while True:
                nl = line_buf.find(b"\n")
                if nl < 0:
                    break
                raw_line = bytes(line_buf[:nl]).rstrip(b"\r ")
                del line_buf[:nl + 1]

                parsed = self._parse_line(raw_line)
                with self._lock:
                    self._stats["lines_received"] += 1
                    if parsed is not None:
                        if len(self._samples) == self._samples.maxlen:
                            self._stats["buffer_overruns"] += 1
                        self._samples.append(parsed)
                        self._stats["samples_parsed"] += 1
                    else:
                        self._stats["lines_dropped"] += 1

            # Bound line_buf in case the device never emits a newline
            if len(line_buf) > self.max_line_bytes:
                line_buf.clear()
                with self._lock:
                    self._stats["lines_dropped"] += 1

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------
    def _parse_line(self, line: bytes) -> np.ndarray | None:
        """Parse ``timestamp_us,CH1,CH2,CH3,CH4`` → ``(n_channels,) float32``."""
        if not line:
            return None
        try:
            text = line.decode("ascii", errors="ignore").strip()
        except Exception:
            return None
        if not text:
            return None
        parts = text.split(",")
        if len(parts) != 1 + self.n_channels:
            return None
        try:
            ts = int(parts[0])
            channels = np.array([float(p) for p in parts[1:]], dtype=np.float32)
        except ValueError:
            return None
        if not np.isfinite(channels).all():
            return None
        self._last_timestamp_us = ts
        # First valid sample: anchor the host↔ESP clock offset.  The host time
        # used is `perf_counter()` at parse time, which is a tight upper bound
        # for the actual ADC sampling instant (USB Full-Speed + queue ≤ few
        # milliseconds).  Subsequent end-to-end latency measurements use this
        # offset, so a single calibration call covers the whole session.
        if self._esp_t0 is None:
            self._esp_t0 = ts
            self._host_t0 = time.perf_counter()
        return channels

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    @property
    def stats(self) -> dict:
        with self._lock:
            return dict(self._stats)

    @property
    def last_timestamp_us(self) -> int | None:
        return self._last_timestamp_us

    @property
    def last_capture_timestamp_us(self) -> int | None:
        """Alias of :attr:`last_timestamp_us` with clearer semantics.

        ``last_timestamp_us`` is the ``timestamp_us`` field of the most recent
        valid CSV line consumed by the parser, which corresponds to the ADC
        sampling instant on the ESP32 — the start of the end-to-end latency
        window measured by the simulator.
        """
        return self._last_timestamp_us

    def host_time_of_capture(self, esp_timestamp_us: int) -> float | None:
        """Convert an ESP32 ``timestamp_us`` to a host ``perf_counter`` time.

        Returns ``None`` if the source hasn't seen any sample yet (offset
        not calibrated).
        """
        if self._host_t0 is None or self._esp_t0 is None:
            return None
        return self._host_t0 + (esp_timestamp_us - self._esp_t0) * 1e-6

    def recalibrate_clock(self) -> None:
        """Forget the current host↔ESP offset so the next parsed sample
        re-anchors it.  Useful after an ESP32 reboot (its ``timestamp_us``
        counter restarts at 0).
        """
        self._host_t0 = None
        self._esp_t0 = None

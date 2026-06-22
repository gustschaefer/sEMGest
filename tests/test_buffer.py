"""Tests for RingBuffer."""

import numpy as np
import pytest

from simulator.core.buffer import RingBuffer


class TestRingBuffer:
    def test_basic_push_and_get(self):
        buf = RingBuffer(n_channels=2, buffer_size=10)
        data = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        buf.push(data)
        result = buf.get_latest(3)
        np.testing.assert_array_equal(result, data)

    def test_single_sample_push(self):
        buf = RingBuffer(n_channels=2, buffer_size=10)
        buf.push(np.array([1.0, 2.0], dtype=np.float32))
        buf.push(np.array([3.0, 4.0], dtype=np.float32))
        result = buf.get_latest(2)
        expected = np.array([[1, 3], [2, 4]], dtype=np.float32)
        np.testing.assert_array_equal(result, expected)

    def test_wrap_around(self):
        buf = RingBuffer(n_channels=1, buffer_size=5)
        # Push 7 samples — wraps around
        for i in range(7):
            buf.push(np.array([[float(i)]], dtype=np.float32))
        result = buf.get_latest(5)
        expected = np.array([[2, 3, 4, 5, 6]], dtype=np.float32)
        np.testing.assert_array_equal(result, expected)

    def test_available_count(self):
        buf = RingBuffer(n_channels=2, buffer_size=10)
        assert buf.available == 0
        buf.push(np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32))
        assert buf.available == 3

    def test_is_ready(self):
        buf = RingBuffer(n_channels=2, buffer_size=100)
        assert not buf.is_ready(10)
        buf.push(np.zeros((2, 10), dtype=np.float32))
        assert buf.is_ready(10)
        assert not buf.is_ready(11)

    def test_clear(self):
        buf = RingBuffer(n_channels=2, buffer_size=10)
        buf.push(np.ones((2, 5), dtype=np.float32))
        buf.clear()
        assert buf.available == 0
        result = buf.get_latest(0)
        assert result.shape == (2, 0)

    def test_get_more_than_available(self):
        buf = RingBuffer(n_channels=1, buffer_size=10)
        buf.push(np.array([[1, 2, 3]], dtype=np.float32))
        result = buf.get_latest(100)
        assert result.shape == (1, 3)

    def test_overflow_push(self):
        """Push more than buffer_size at once."""
        buf = RingBuffer(n_channels=1, buffer_size=5)
        data = np.arange(10, dtype=np.float32).reshape(1, -1)
        buf.push(data)
        result = buf.get_latest(5)
        expected = np.array([[5, 6, 7, 8, 9]], dtype=np.float32)
        np.testing.assert_array_equal(result, expected)

    def test_chronological_order_after_wrap(self):
        """Ensure get_latest returns data in chronological order after wrapping."""
        buf = RingBuffer(n_channels=1, buffer_size=4)
        # Push 6 individual samples
        for i in range(6):
            buf.push(np.array([[float(i)]]))
        result = buf.get_latest(4)
        expected = np.array([[2, 3, 4, 5]], dtype=np.float32)
        np.testing.assert_array_equal(result, expected)

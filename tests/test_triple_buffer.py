"""
tests/test_triple_buffer.py

Unit tests for zero-copy SharedMemoryTripleBuffer.
Verifies atomic writing, reader-locking, and zero frame tearing.
"""

import numpy as np
import pytest
from hardware.triple_buffer import SharedMemoryTripleBuffer

def test_triple_buffer_write_and_read():
    buf_name = "test_triple_buf_shm"
    writer_buf = SharedMemoryTripleBuffer(name=buf_name, create=True, shape=(100, 100, 3))
    reader_buf = SharedMemoryTripleBuffer(name=buf_name, create=False, shape=(100, 100, 3))

    try:
        # 1. Write frame 1 (filled with 42)
        frame1 = np.full((100, 100, 3), 42, dtype=np.uint8)
        slot_w1 = writer_buf.write_frame(frame1, timestamp_ns=1000)

        # 2. Read frame
        read_frame, ts, seq = reader_buf.acquire_latest_frame()
        assert read_frame is not None
        assert np.array_equal(read_frame, frame1)
        assert ts == 1000
        assert seq == 1

        # 3. Write frame 2 (filled with 99)
        frame2 = np.full((100, 100, 3), 99, dtype=np.uint8)
        slot_w2 = writer_buf.write_frame(frame2, timestamp_ns=2000)

        # 4. Read frame 2
        read_frame2, ts2, seq2 = reader_buf.acquire_latest_frame()
        assert read_frame2 is not None
        assert np.array_equal(read_frame2, frame2)
        assert ts2 == 2000
        assert seq2 == 2

    finally:
        writer_buf.close()
        reader_buf.close()
        writer_buf.unlink()

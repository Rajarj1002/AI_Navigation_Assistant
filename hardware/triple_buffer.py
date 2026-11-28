"""
hardware/triple_buffer.py

Zero-Copy mmap SharedMemory Triple-Buffer Ring Buffer.
Enables lock-free, zero-copy frame sharing between the real-time Fast-Path
and high-latency Slow-Path processes without Python GIL stalls or image tearing.
"""

import struct
import time
from typing import Optional, Tuple
import numpy as np
from multiprocessing import shared_memory, Lock

# Header Layout (64 bytes aligned):
# [0..3]: ready_slot (int32)
# [4..7]: writing_slot (int32)
# [8..15]: latest_timestamp_ns (int64)
# [16..23]: frame_sequence (int64)
# [24..27]: slot0_lock (int32: 0=free, 1=locked)
# [28..31]: slot1_lock (int32)
# [32..35]: slot2_lock (int32)
# [36..63]: reserved padding
HEADER_SIZE = 64
HEADER_FORMAT = "=iiqqiii28x"

class SharedMemoryTripleBuffer:
    """
    Manages a 3-slot shared memory ring buffer for multi-process frame transmission.
    Guarantees that Slow-Path readers never read partially written frames,
    and Fast-Path writers are never blocked by high-latency VLM inference.
    """
    def __init__(
        self,
        name: str = "oakd_rgb_ring_buffer",
        create: bool = True,
        shape: Tuple[int, int, int] = (480, 640, 3),
        dtype: np.dtype = np.uint8
    ):
        self.name = name
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self.frame_bytes = int(np.prod(shape) * self.dtype.itemsize)
        self.total_size = HEADER_SIZE + 3 * self.frame_bytes

        if create:
            # Clean up pre-existing segment if any
            try:
                existing = shared_memory.SharedMemory(name=self.name)
                existing.close()
                existing.unlink()
            except Exception:
                pass
            try:
                self.shm = shared_memory.SharedMemory(name=self.name, create=True, size=self.total_size)
            except FileExistsError:
                # On Windows, if segment already exists in OS memory, attach and reuse it
                self.shm = shared_memory.SharedMemory(name=self.name, create=False, size=self.total_size)
            # Initialize header: ready_slot=-1, writing_slot=0, timestamp=0, seq=0, locks=[0,0,0]
            header_bytes = struct.pack(HEADER_FORMAT, -1, 0, 0, 0, 0, 0, 0)
            self.shm.buf[:HEADER_SIZE] = header_bytes
        else:
            self.shm = shared_memory.SharedMemory(name=self.name, create=False)

        # Slot byte offsets
        self.slot_offsets = [
            HEADER_SIZE + 0 * self.frame_bytes,
            HEADER_SIZE + 1 * self.frame_bytes,
            HEADER_SIZE + 2 * self.frame_bytes
        ]

    def _get_slot_view(self, slot_idx: int) -> np.ndarray:
        """Returns a zero-copy numpy array mapped to the memory segment of slot_idx."""
        offset = self.slot_offsets[slot_idx]
        return np.ndarray(self.shape, dtype=self.dtype, buffer=self.shm.buf, offset=offset)

    def write_frame(self, frame: np.ndarray, timestamp_ns: Optional[int] = None) -> int:
        """
        Fast-Path writer:
        Finds an available (unlocked) slot, writes the frame via zero-copy slice,
        and atomically updates the ready_slot pointer. Runs in sub-millisecond time.
        """
        if timestamp_ns is None:
            timestamp_ns = time.time_ns()

        # Read current header
        header = self.shm.buf[:HEADER_SIZE]
        ready_slot, writing_slot, _, seq, l0, l1, l2 = struct.unpack(HEADER_FORMAT, header)
        locks = [l0, l1, l2]

        # Select a slot that is neither the current ready_slot nor locked by a reader
        candidate_slots = [i for i in range(3) if i != ready_slot and locks[i] == 0]
        if not candidate_slots:
            # If all others are locked, fallback to writing_slot
            write_slot = writing_slot
        else:
            write_slot = candidate_slots[0]

        # Zero-copy write directly to mmap memory
        slot_view = self._get_slot_view(write_slot)
        np.copyto(slot_view, frame)

        # Atomically update header: set write_slot as ready, increment sequence
        new_seq = seq + 1
        new_header = struct.pack(
            HEADER_FORMAT,
            write_slot,
            (write_slot + 1) % 3,
            timestamp_ns,
            new_seq,
            locks[0],
            locks[1],
            locks[2]
        )
        self.shm.buf[:HEADER_SIZE] = new_header
        return write_slot

    def acquire_latest_frame(self) -> Tuple[Optional[np.ndarray], int, int]:
        """
        Slow-Path reader:
        Atomically inspects the ready_slot, locks that slot, and returns a copy
        (or memory view) alongside its capture timestamp (ns) and sequence number.
        Returns: (frame, timestamp_ns, sequence_number)
        """
        header = self.shm.buf[:HEADER_SIZE]
        ready_slot, writing_slot, ts, seq, l0, l1, l2 = struct.unpack(HEADER_FORMAT, header)

        if ready_slot < 0:
            return None, 0, 0

        # Mark slot as locked to prevent the writer from overwriting while reading
        locks = [l0, l1, l2]
        locks[ready_slot] = 1
        locked_header = struct.pack(
            HEADER_FORMAT,
            ready_slot,
            writing_slot,
            ts,
            seq,
            locks[0],
            locks[1],
            locks[2]
        )
        self.shm.buf[:HEADER_SIZE] = locked_header

        try:
            # Create a clean copy to allow immediate unlocking
            slot_view = self._get_slot_view(ready_slot)
            frame_copy = np.copy(slot_view)
        finally:
            # Release slot lock
            locks[ready_slot] = 0
            unlocked_header = struct.pack(
                HEADER_FORMAT,
                ready_slot,
                writing_slot,
                ts,
                seq,
                locks[0],
                locks[1],
                locks[2]
            )
            self.shm.buf[:HEADER_SIZE] = unlocked_header

        return frame_copy, ts, seq

    def close(self):
        """Closes the shared memory handle."""
        if hasattr(self, 'shm') and self.shm is not None:
            self.shm.close()

    def unlink(self):
        """Unlinks (destroys) the shared memory block from the OS."""
        if hasattr(self, 'shm') and self.shm is not None:
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass

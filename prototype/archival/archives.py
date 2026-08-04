from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import zlib

import numpy as np

from prototype.archival.snapshot import (
    SnapshotLayout,
    capture_dynamic_state,
    capture_static_state,
)
from prototype.model import MiniModel


SNAPSHOT_KIND = "snapshot"
DELTA_KIND = "delta"


def _xor_bytes(
    left: bytes,
    right: bytes,
) -> bytes:
    """Return the bytewise XOR of two equally sized payloads."""

    if len(left) != len(right):
        raise ValueError(
            "XOR payloads must have equal lengths. "
            f"Received {len(left)} and {len(right)} bytes."
        )

    left_array = np.frombuffer(
        left,
        dtype=np.uint8,
    )

    right_array = np.frombuffer(
        right,
        dtype=np.uint8,
    )

    return np.bitwise_xor(
        left_array,
        right_array,
    ).tobytes()


@dataclass(frozen=True)
class ArchiveEntry:
    """One encoded monthly state inside an archive."""

    month: int
    kind: str
    payload: bytes
    raw_nbytes: int

    @property
    def stored_nbytes(self) -> int:
        """Return the number of stored payload bytes."""

        return len(self.payload)


class HistoricalArchive(ABC):
    """Base class for complete historical archive strategies."""

    def __init__(self) -> None:
        self.dynamic_layout: SnapshotLayout | None = None
        self.static_layout: SnapshotLayout | None = None

        self.static_payload: bytes = b""

        self._entries: list[ArchiveEntry] = []

    @property
    def entries(self) -> tuple[ArchiveEntry, ...]:
        """Return immutable access to the encoded entries."""

        return tuple(self._entries)

    @property
    def months(self) -> tuple[int, ...]:
        """Return all archived months."""

        return tuple(
            entry.month
            for entry in self._entries
        )

    @property
    def record_kinds(self) -> tuple[str, ...]:
        """Return whether each entry is a snapshot or delta."""

        return tuple(
            entry.kind
            for entry in self._entries
        )

    @property
    def static_payload_bytes(self) -> int:
        """Return bytes used by static arrays stored once."""

        return len(self.static_payload)

    @property
    def dynamic_payload_bytes(self) -> int:
        """Return encoded bytes used by monthly states."""

        return sum(
            entry.stored_nbytes
            for entry in self._entries
        )

    @property
    def total_payload_bytes(self) -> int:
        """Return static and dynamic archive payload bytes."""

        return (
            self.static_payload_bytes
            + self.dynamic_payload_bytes
        )

    @property
    def raw_dynamic_bytes(self) -> int:
        """Return uncompressed monthly snapshot bytes."""

        return sum(
            entry.raw_nbytes
            for entry in self._entries
        )

    def record(
        self,
        model: MiniModel,
    ) -> None:
        """Capture and encode one completed model state."""

        expected_month = len(self._entries)

        if model.month != expected_month:
            raise ValueError(
                "Archive records must be added in consecutive "
                "month order beginning with month 0. "
                f"Expected month {expected_month}, "
                f"but received month {model.month}."
            )

        dynamic_state = capture_dynamic_state(
            model
        )

        if self.dynamic_layout is None:
            self.dynamic_layout = (
                SnapshotLayout.from_snapshot(
                    dynamic_state
                )
            )

            static_state = capture_static_state(
                model
            )

            self.static_layout = (
                SnapshotLayout.from_snapshot(
                    static_state
                )
            )

            self.static_payload = (
                self.static_layout.encode(
                    static_state
                )
            )

        raw_payload = self.dynamic_layout.encode(
            dynamic_state
        )

        entry = self._encode_entry(
            month=model.month,
            raw_payload=raw_payload,
        )

        if entry.month != model.month:
            raise RuntimeError(
                "Archive strategy returned an entry "
                "for the wrong month."
            )

        if entry.raw_nbytes != len(
            raw_payload
        ):
            raise RuntimeError(
                "Archive strategy reported an incorrect "
                "raw payload size."
            )

        if entry.kind not in {
            SNAPSHOT_KIND,
            DELTA_KIND,
        }:
            raise RuntimeError(
                f"Unknown archive entry kind: {entry.kind}."
            )

        self._entries.append(entry)

    def reconstruct(
        self,
        month: int,
    ) -> dict[str, np.ndarray]:
        """Reconstruct the complete dynamic state for one month."""

        if self.dynamic_layout is None:
            raise ValueError(
                "The archive does not contain any records."
            )

        if (
            month < 0
            or month >= len(self._entries)
        ):
            raise IndexError(
                f"Archived month {month} is unavailable."
            )

        raw_payload = (
            self._reconstruct_payload(month)
        )

        return self.dynamic_layout.decode(
            raw_payload
        )

    def reconstruct_static(
        self,
    ) -> dict[str, np.ndarray]:
        """Reconstruct arrays stored once for the whole archive."""

        if self.static_layout is None:
            raise ValueError(
                "The archive does not contain static state."
            )

        return self.static_layout.decode(
            self.static_payload
        )

    @abstractmethod
    def _encode_entry(
        self,
        month: int,
        raw_payload: bytes,
    ) -> ArchiveEntry:
        """Encode one raw monthly payload."""

    @abstractmethod
    def _reconstruct_payload(
        self,
        month: int,
    ) -> bytes:
        """Reconstruct one raw monthly payload."""


class RawSnapshotArchive(HistoricalArchive):
    """Store every monthly state without compression."""

    def _encode_entry(
        self,
        month: int,
        raw_payload: bytes,
    ) -> ArchiveEntry:
        return ArchiveEntry(
            month=month,
            kind=SNAPSHOT_KIND,
            payload=raw_payload,
            raw_nbytes=len(raw_payload),
        )

    def _reconstruct_payload(
        self,
        month: int,
    ) -> bytes:
        return self._entries[month].payload


class CompressedArchive(HistoricalArchive):
    """Base class for archives using zlib compression."""

    def __init__(
        self,
        compression_level: int = 6,
    ) -> None:
        super().__init__()

        if not 0 <= compression_level <= 9:
            raise ValueError(
                "Compression level must be between "
                "0 and 9."
            )

        self.compression_level = (
            compression_level
        )

    def _compress(
        self,
        payload: bytes,
    ) -> bytes:
        return zlib.compress(
            payload,
            level=self.compression_level,
        )

    @staticmethod
    def _decompress(
        payload: bytes,
    ) -> bytes:
        return zlib.decompress(payload)


class CompressedSnapshotArchive(
    CompressedArchive
):
    """Compress every monthly snapshot independently."""

    def _encode_entry(
        self,
        month: int,
        raw_payload: bytes,
    ) -> ArchiveEntry:
        return ArchiveEntry(
            month=month,
            kind=SNAPSHOT_KIND,
            payload=self._compress(
                raw_payload
            ),
            raw_nbytes=len(raw_payload),
        )

    def _reconstruct_payload(
        self,
        month: int,
    ) -> bytes:
        return self._decompress(
            self._entries[month].payload
        )


class CompressedDeltaArchive(
    CompressedArchive,
    ABC,
):
    """Base class for compressed XOR-delta archives."""

    def __init__(
        self,
        compression_level: int = 6,
    ) -> None:
        super().__init__(
            compression_level=compression_level
        )

        self._previous_raw_payload: (
            bytes | None
        ) = None

    @abstractmethod
    def _is_checkpoint(
        self,
        month: int,
    ) -> bool:
        """Return whether this month stores a full snapshot."""

    def _encode_entry(
        self,
        month: int,
        raw_payload: bytes,
    ) -> ArchiveEntry:
        is_checkpoint = (
            self._previous_raw_payload is None
            or self._is_checkpoint(month)
        )

        if is_checkpoint:
            kind = SNAPSHOT_KIND
            payload_to_compress = raw_payload
        else:
            kind = DELTA_KIND

            payload_to_compress = _xor_bytes(
                raw_payload,
                self._previous_raw_payload,
            )

        entry = ArchiveEntry(
            month=month,
            kind=kind,
            payload=self._compress(
                payload_to_compress
            ),
            raw_nbytes=len(raw_payload),
        )

        self._previous_raw_payload = (
            raw_payload
        )

        return entry

    def _reconstruct_payload(
        self,
        month: int,
    ) -> bytes:
        checkpoint_index = month

        while (
            self._entries[
                checkpoint_index
            ].kind
            != SNAPSHOT_KIND
        ):
            checkpoint_index -= 1

        current_payload = self._decompress(
            self._entries[
                checkpoint_index
            ].payload
        )

        for entry_index in range(
            checkpoint_index + 1,
            month + 1,
        ):
            entry = self._entries[
                entry_index
            ]

            decoded_payload = (
                self._decompress(
                    entry.payload
                )
            )

            if entry.kind == SNAPSHOT_KIND:
                current_payload = (
                    decoded_payload
                )
            else:
                current_payload = _xor_bytes(
                    current_payload,
                    decoded_payload,
                )

        return current_payload


class DeltaArchive(
    CompressedDeltaArchive
):
    """Store month 0 followed by compressed XOR deltas."""

    def _is_checkpoint(
        self,
        month: int,
    ) -> bool:
        return month == 0


class CheckpointedDeltaArchive(
    CompressedDeltaArchive
):
    """Store periodic snapshots with XOR deltas between them."""

    def __init__(
        self,
        checkpoint_interval: int = 12,
        compression_level: int = 6,
    ) -> None:
        if checkpoint_interval < 1:
            raise ValueError(
                "Checkpoint interval must be at least 1."
            )

        super().__init__(
            compression_level=compression_level
        )

        self.checkpoint_interval = (
            checkpoint_interval
        )

    def _is_checkpoint(
        self,
        month: int,
    ) -> bool:
        return (
            month
            % self.checkpoint_interval
            == 0
        )
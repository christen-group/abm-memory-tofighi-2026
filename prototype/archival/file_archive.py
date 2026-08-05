from __future__ import annotations
from collections.abc import Iterator

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any
import zlib
import time

import numpy as np

from prototype.archival.snapshot import (
    SnapshotLayout,
    capture_dynamic_state,
    capture_static_state,
)
from prototype.model import MiniModel


ARCHIVE_FORMAT_VERSION = 1

RAW_SNAPSHOT = "raw_snapshot"
COMPRESSED_SNAPSHOT = "compressed_snapshot"
DELTA = "delta"
CHECKPOINTED_DELTA = "checkpointed_delta"

SNAPSHOT_KIND = "snapshot"
DELTA_KIND = "delta"

SUPPORTED_STRATEGIES = {
    RAW_SNAPSHOT,
    COMPRESSED_SNAPSHOT,
    DELTA,
    CHECKPOINTED_DELTA,
}


def _xor_bytes(
    left: bytes,
    right: bytes,
) -> bytes:
    """Return the bytewise XOR of equally sized payloads."""

    if len(left) != len(right):
        raise ValueError(
            "XOR payloads must have equal lengths. "
            f"Received {len(left)} and "
            f"{len(right)} bytes."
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

def _replace_with_retry(
    source_path: Path,
    target_path: Path,
    attempts: int = 20,
    initial_delay_seconds: float = 0.05,
) -> None:
    """Replace a file, retrying transient Windows access failures."""

    delay_seconds = initial_delay_seconds

    for attempt in range(attempts):
        try:
            source_path.replace(
                target_path
            )

            return

        except PermissionError:
            if attempt == attempts - 1:
                raise

            time.sleep(
                delay_seconds
            )

            delay_seconds = min(
                delay_seconds * 1.5,
                0.5,
            )


@dataclass(frozen=True)
class FileArchiveEntry:
    """Metadata for one incrementally written archive entry."""

    month: int
    kind: str
    filename: str
    raw_nbytes: int
    stored_nbytes: int


class IncrementalFileArchive:
    """Write complete model history incrementally to disk.

    Only one previous raw snapshot is retained when delta encoding is
    required. Earlier monthly payloads remain exclusively on disk.
    """

    def __init__(
        self,
        directory: Path | str,
        strategy: str,
        compression_level: int = 6,
        checkpoint_interval: int = 12,
        overwrite: bool = False,
    ) -> None:
        if strategy not in SUPPORTED_STRATEGIES:
            raise ValueError(
                "Unsupported archive strategy: "
                f"'{strategy}'."
            )

        if not 0 <= compression_level <= 9:
            raise ValueError(
                "Compression level must be "
                "between 0 and 9."
            )

        if checkpoint_interval < 1:
            raise ValueError(
                "Checkpoint interval must be "
                "at least 1."
            )

        self.directory = Path(directory)
        self.entries_directory = (
            self.directory / "entries"
        )

        if (
            self.directory.exists()
            and any(self.directory.iterdir())
            and not overwrite
        ):
            raise FileExistsError(
                "Archive directory already contains "
                f"data: {self.directory}"
            )

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.entries_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.strategy = strategy
        self.compression_level = (
            compression_level
        )

        self.checkpoint_interval = (
            checkpoint_interval
        )

        self.dynamic_layout: (
            SnapshotLayout | None
        ) = None

        self.static_layout: (
            SnapshotLayout | None
        ) = None

        self._index: list[
            FileArchiveEntry
        ] = []

        self._previous_raw_payload: (
            bytes | None
        ) = None

        self._read_only = False

    @classmethod
    def open(
        cls,
        directory: Path | str,
    ) -> IncrementalFileArchive:
        """Open an existing archive for reconstruction."""

        directory = Path(directory)
        manifest_path = (
            directory / "manifest.json"
        )

        if not manifest_path.exists():
            raise FileNotFoundError(
                "Archive manifest was not found: "
                f"{manifest_path}"
            )

        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

        archive = cls.__new__(cls)

        archive.directory = directory
        archive.entries_directory = (
            directory / "entries"
        )

        archive.strategy = str(
            manifest["strategy"]
        )

        archive.compression_level = int(
            manifest["compression_level"]
        )

        archive.checkpoint_interval = int(
            manifest["checkpoint_interval"]
        )

        archive.dynamic_layout = (
            SnapshotLayout.from_manifest(
                manifest["dynamic_layout"]
            )
        )

        archive.static_layout = (
            SnapshotLayout.from_manifest(
                manifest["static_layout"]
            )
        )

        archive._index = [
            FileArchiveEntry(
                month=int(entry["month"]),
                kind=str(entry["kind"]),
                filename=str(entry["filename"]),
                raw_nbytes=int(
                    entry["raw_nbytes"]
                ),
                stored_nbytes=int(
                    entry["stored_nbytes"]
                ),
            )
            for entry in manifest["entries"]
        ]

        archive._previous_raw_payload = None
        archive._read_only = True

        return archive

    @property
    def entries(
        self,
    ) -> tuple[FileArchiveEntry, ...]:
        """Return immutable archive-index entries."""

        return tuple(self._index)

    @property
    def months(
        self,
    ) -> tuple[int, ...]:
        """Return all archived months."""

        return tuple(
            entry.month
            for entry in self._index
        )

    @property
    def record_kinds(
        self,
    ) -> tuple[str, ...]:
        """Return the stored record kind for each month."""

        return tuple(
            entry.kind
            for entry in self._index
        )

    @property
    def raw_dynamic_bytes(
        self,
    ) -> int:
        """Return raw bytes represented by all monthly states."""

        return sum(
            entry.raw_nbytes
            for entry in self._index
        )

    @property
    def stored_dynamic_bytes(
        self,
    ) -> int:
        """Return monthly payload bytes written to disk."""

        return sum(
            entry.stored_nbytes
            for entry in self._index
        )

    @property
    def static_payload_bytes(
        self,
    ) -> int:
        """Return bytes used by static state stored once."""

        static_path = (
            self.directory / "static.bin"
        )

        if not static_path.exists():
            return 0

        return static_path.stat().st_size

    @property
    def total_payload_bytes(
        self,
    ) -> int:
        """Return static and dynamic payload bytes."""

        return (
            self.static_payload_bytes
            + self.stored_dynamic_bytes
        )

    @property
    def buffered_dynamic_bytes(
        self,
    ) -> int:
        """Return raw monthly payload currently retained in memory."""

        if self._previous_raw_payload is None:
            return 0

        return len(
            self._previous_raw_payload
        )

    @property
    def total_directory_bytes(
        self,
    ) -> int:
        """Return complete archive-directory size."""

        return sum(
            path.stat().st_size
            for path in self.directory.rglob("*")
            if path.is_file()
        )

    def record(
        self,
        model: MiniModel,
    ) -> None:
        """Capture and immediately write one monthly state."""

        if self._read_only:
            raise RuntimeError(
                "An archive opened from disk is "
                "read-only."
            )

        expected_month = len(
            self._index
        )

        if model.month != expected_month:
            raise ValueError(
                "Archive records must be consecutive "
                "and begin at month 0. "
                f"Expected month {expected_month}, "
                f"but received month {model.month}."
            )

        dynamic_state = capture_dynamic_state(
            model
        )

        if self.dynamic_layout is None:
            self._initialise_layouts(
                model=model,
                dynamic_state=dynamic_state,
            )

        if self.dynamic_layout is None:
            raise RuntimeError(
                "Dynamic archive layout was not "
                "initialised."
            )

        raw_payload = (
            self.dynamic_layout.encode(
                dynamic_state
            )
        )

        kind, stored_payload = (
            self._encode_payload(
                month=model.month,
                raw_payload=raw_payload,
            )
        )

        filename = (
            f"month_{model.month:06d}.bin"
        )

        entry_path = (
            self.entries_directory
            / filename
        )

        entry_path.write_bytes(
            stored_payload
        )

        self._index.append(
            FileArchiveEntry(
                month=model.month,
                kind=kind,
                filename=filename,
                raw_nbytes=len(raw_payload),
                stored_nbytes=len(
                    stored_payload
                ),
            )
        )

        if self.strategy in {
            DELTA,
            CHECKPOINTED_DELTA,
        }:
            self._previous_raw_payload = (
                raw_payload
            )
        else:
            self._previous_raw_payload = None

        self._write_manifest()

    def _initialise_layouts(
        self,
        model: MiniModel,
        dynamic_state: dict[
            str,
            np.ndarray,
        ],
    ) -> None:
        """Create layouts and write static state once."""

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

        static_payload = (
            self.static_layout.encode(
                static_state
            )
        )

        (
            self.directory / "static.bin"
        ).write_bytes(
            static_payload
        )

    def _encode_payload(
        self,
        month: int,
        raw_payload: bytes,
    ) -> tuple[str, bytes]:
        """Encode one raw snapshot according to the strategy."""

        if self.strategy == RAW_SNAPSHOT:
            return (
                SNAPSHOT_KIND,
                raw_payload,
            )

        if self.strategy == COMPRESSED_SNAPSHOT:
            return (
                SNAPSHOT_KIND,
                self._compress(
                    raw_payload
                ),
            )

        is_checkpoint = (
            self._previous_raw_payload is None
        )

        if (
            self.strategy
            == CHECKPOINTED_DELTA
            and (
                month
                % self.checkpoint_interval
                == 0
            )
        ):
            is_checkpoint = True

        if is_checkpoint:
            return (
                SNAPSHOT_KIND,
                self._compress(
                    raw_payload
                ),
            )

        if self._previous_raw_payload is None:
            raise RuntimeError(
                "Delta encoding requires the "
                "previous raw payload."
            )

        delta_payload = _xor_bytes(
            raw_payload,
            self._previous_raw_payload,
        )

        return (
            DELTA_KIND,
            self._compress(
                delta_payload
            ),
        )

    def _compress(
        self,
        payload: bytes,
    ) -> bytes:
        """Compress a payload using the configured level."""

        return zlib.compress(
            payload,
            level=self.compression_level,
        )

    @staticmethod
    def _decompress(
        payload: bytes,
    ) -> bytes:
        """Decompress one archive payload."""

        return zlib.decompress(
            payload
        )

    def reconstruct(
        self,
        month: int,
    ) -> dict[str, np.ndarray]:
        """Reconstruct one complete dynamic monthly state."""

        if self.dynamic_layout is None:
            raise ValueError(
                "The archive contains no "
                "dynamic layout."
            )

        raw_payload = (
            self._reconstruct_raw_payload(
                month
            )
        )

        return self.dynamic_layout.decode(
            raw_payload
        )

    def iter_reconstructed(
        self,
    ) -> Iterator[
        tuple[
            int,
            dict[str, np.ndarray],
        ]
    ]:
        """Reconstruct the complete trajectory sequentially.

        Each stored entry is read and decoded exactly once. This avoids
        repeatedly replaying the same delta chain when reconstructing
        the full historical trajectory.
        """

        if self.dynamic_layout is None:
            raise ValueError(
                "The archive contains no "
                "dynamic layout."
            )

        current_raw_payload: (
            bytes | None
        ) = None

        for entry_index, entry in enumerate(
            self._index
        ):
            stored_payload = self._read_entry(
                entry_index
            )

            if self.strategy == RAW_SNAPSHOT:
                current_raw_payload = (
                    stored_payload
                )

            elif (
                self.strategy
                == COMPRESSED_SNAPSHOT
            ):
                current_raw_payload = (
                    self._decompress(
                        stored_payload
                    )
                )

            else:
                decoded_payload = (
                    self._decompress(
                        stored_payload
                    )
                )

                if entry.kind == SNAPSHOT_KIND:
                    current_raw_payload = (
                        decoded_payload
                    )

                else:
                    if current_raw_payload is None:
                        raise RuntimeError(
                            "A delta entry cannot be "
                            "decoded without a preceding "
                            "snapshot."
                        )

                    current_raw_payload = (
                        _xor_bytes(
                            current_raw_payload,
                            decoded_payload,
                        )
                    )

            if current_raw_payload is None:
                raise RuntimeError(
                    "Archive reconstruction did not "
                    "produce a raw payload."
                )

            yield (
                entry.month,
                self.dynamic_layout.decode(
                    current_raw_payload
                ),
            )

    def reconstruct_static(
        self,
    ) -> dict[str, np.ndarray]:
        """Reconstruct model arrays stored once."""

        if self.static_layout is None:
            raise ValueError(
                "The archive contains no "
                "static layout."
            )

        static_payload = (
            self.directory
            / "static.bin"
        ).read_bytes()

        return self.static_layout.decode(
            static_payload
        )

    def _reconstruct_raw_payload(
        self,
        month: int,
    ) -> bytes:
        """Reconstruct the raw bytes for one month."""

        if (
            month < 0
            or month >= len(self._index)
        ):
            raise IndexError(
                f"Archived month {month} "
                "is unavailable."
            )

        if self.strategy == RAW_SNAPSHOT:
            return self._read_entry(
                month
            )

        if self.strategy == COMPRESSED_SNAPSHOT:
            return self._decompress(
                self._read_entry(month)
            )

        checkpoint_index = month

        while (
            self._index[
                checkpoint_index
            ].kind
            != SNAPSHOT_KIND
        ):
            checkpoint_index -= 1

        current_payload = (
            self._decompress(
                self._read_entry(
                    checkpoint_index
                )
            )
        )

        for entry_index in range(
            checkpoint_index + 1,
            month + 1,
        ):
            entry = self._index[
                entry_index
            ]

            decoded_payload = (
                self._decompress(
                    self._read_entry(
                        entry_index
                    )
                )
            )

            if entry.kind == SNAPSHOT_KIND:
                current_payload = (
                    decoded_payload
                )
            else:
                current_payload = (
                    _xor_bytes(
                        current_payload,
                        decoded_payload,
                    )
                )

        return current_payload

    def _read_entry(
        self,
        month: int,
    ) -> bytes:
        """Read the stored payload for one month."""

        entry = self._index[month]

        return (
            self.entries_directory
            / entry.filename
        ).read_bytes()

    def _write_manifest(
        self,
    ) -> None:
        """Write an updated, JSON-compatible archive manifest."""

        if (
            self.dynamic_layout is None
            or self.static_layout is None
        ):
            raise RuntimeError(
                "Archive layouts must exist before "
                "writing the manifest."
            )

        manifest: dict[
            str,
            Any,
        ] = {
            "format_version": (
                ARCHIVE_FORMAT_VERSION
            ),
            "strategy": self.strategy,
            "compression_level": (
                self.compression_level
            ),
            "checkpoint_interval": (
                self.checkpoint_interval
            ),
            "dynamic_layout": (
                self.dynamic_layout.to_manifest()
            ),
            "static_layout": (
                self.static_layout.to_manifest()
            ),
            "static_file": "static.bin",
            "entries": [
                asdict(entry)
                for entry in self._index
            ],
        }

        temporary_path = (
            self.directory
            / "manifest.json.tmp"
        )

        manifest_path = (
            self.directory
            / "manifest.json"
        )

        temporary_path.write_text(
            json.dumps(
                manifest,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

        _replace_with_retry(
            source_path=temporary_path,
            target_path=manifest_path,
        )
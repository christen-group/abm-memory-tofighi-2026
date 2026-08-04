from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np

from prototype.model import MiniModel


POPULATION_NAMES = (
    "firms",
    "individuals",
    "households",
)


def _copy_array(
    value: Any,
    field_name: str,
) -> np.ndarray:
    """Create an independent contiguous array for archival."""

    array = np.asarray(value)

    if array.dtype.hasobject:
        raise TypeError(
            "Archive fields may not use object dtype. "
            f"Field: '{field_name}'."
        )

    return np.ascontiguousarray(array).copy()


def capture_dynamic_state(
    model: MiniModel,
) -> dict[str, np.ndarray]:
    """Capture the current dynamic state of the model.

    Only the current value of each time-series field is captured.
    Complete historical values are reconstructed by recording one
    snapshot per simulated month.
    """

    snapshot: dict[str, np.ndarray] = {}

    for population_name in POPULATION_NAMES:
        population = getattr(
            model,
            population_name,
        )

        field_names = sorted(
            population.ts.data
        )

        for field_name in field_names:
            archive_name = (
                f"{population_name}.{field_name}"
            )

            snapshot[archive_name] = _copy_array(
                population.ts.current(field_name),
                archive_name,
            )

    return snapshot


def capture_static_state(
    model: MiniModel,
) -> dict[str, np.ndarray]:
    """Capture model arrays that do not form part of monthly history.

    Static arrays are intended to be stored once rather than repeated
    in every monthly snapshot.
    """

    static_state: dict[str, np.ndarray] = {}

    for population_name in POPULATION_NAMES:
        population = getattr(
            model,
            population_name,
        )

        for field_name, value in sorted(
            population.states.items()
        ):
            if not isinstance(
                value,
                np.ndarray,
            ):
                continue

            archive_name = (
                f"{population_name}."
                f"states.{field_name}"
            )

            static_state[archive_name] = (
                _copy_array(
                    value,
                    archive_name,
                )
            )

    # Capital-input delays are structurally fixed but are stored
    # directly on the firm population rather than in its states.
    capital_input_delays = getattr(
        model.firms,
        "capital_input_delays",
        None,
    )

    if isinstance(
        capital_input_delays,
        np.ndarray,
    ):
        archive_name = (
            "firms.capital_input_delays"
        )

        static_state[archive_name] = (
            _copy_array(
                capital_input_delays,
                archive_name,
            )
        )

    return static_state


@dataclass(frozen=True)
class ArraySpec:
    """Storage description of one archived array."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    offset: int
    nbytes: int


@dataclass(frozen=True)
class SnapshotLayout:
    """Fixed binary layout shared by every monthly snapshot."""

    fields: tuple[ArraySpec, ...]
    total_nbytes: int

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Mapping[
            str,
            np.ndarray,
        ],
    ) -> SnapshotLayout:
        """Create a deterministic layout from one snapshot."""

        if not snapshot:
            raise ValueError(
                "A snapshot layout requires at least "
                "one array."
            )

        field_specs: list[ArraySpec] = []
        offset = 0

        for name in sorted(snapshot):
            array = np.asarray(
                snapshot[name]
            )

            if array.dtype.hasobject:
                raise TypeError(
                    "Archive fields may not use "
                    f"object dtype. Field: '{name}'."
                )

            field_specs.append(
                ArraySpec(
                    name=name,
                    dtype=array.dtype.str,
                    shape=tuple(array.shape),
                    offset=offset,
                    nbytes=array.nbytes,
                )
            )

            offset += array.nbytes

        return cls(
            fields=tuple(field_specs),
            total_nbytes=offset,
        )

    @property
    def field_names(
        self,
    ) -> tuple[str, ...]:
        """Return archive field names in binary storage order."""

        return tuple(
            field.name
            for field in self.fields
        )

    def encode(
        self,
        snapshot: Mapping[
            str,
            np.ndarray,
        ],
    ) -> bytes:
        """Encode one snapshot into its fixed binary representation."""

        expected_fields = set(
            self.field_names
        )

        received_fields = set(
            snapshot
        )

        if received_fields != expected_fields:
            missing_fields = (
                expected_fields
                - received_fields
            )

            unexpected_fields = (
                received_fields
                - expected_fields
            )

            raise ValueError(
                "Snapshot fields do not match "
                "the archive layout. "
                f"Missing: {sorted(missing_fields)}. "
                f"Unexpected: "
                f"{sorted(unexpected_fields)}."
            )

        payload = bytearray(
            self.total_nbytes
        )

        for field in self.fields:
            array = np.asarray(
                snapshot[field.name]
            )

            if tuple(array.shape) != field.shape:
                raise ValueError(
                    f"Field '{field.name}' has shape "
                    f"{array.shape}, but expected "
                    f"{field.shape}."
                )

            if array.dtype.str != field.dtype:
                raise ValueError(
                    f"Field '{field.name}' has dtype "
                    f"{array.dtype.str}, but expected "
                    f"{field.dtype}."
                )

            contiguous_array = (
                np.ascontiguousarray(array)
            )

            start = field.offset
            end = start + field.nbytes

            payload[start:end] = (
                contiguous_array.tobytes(
                    order="C"
                )
            )

        return bytes(payload)

    def decode(
        self,
        payload: bytes,
    ) -> dict[str, np.ndarray]:
        """Reconstruct all arrays from an encoded snapshot."""

        if len(payload) != self.total_nbytes:
            raise ValueError(
                "Snapshot payload has "
                f"{len(payload)} bytes, but "
                f"{self.total_nbytes} bytes "
                "were expected."
            )

        payload_view = memoryview(
            payload
        )

        snapshot: dict[
            str,
            np.ndarray,
        ] = {}

        for field in self.fields:
            start = field.offset
            end = start + field.nbytes

            array = np.frombuffer(
                payload_view[start:end],
                dtype=np.dtype(field.dtype),
            )

            snapshot[field.name] = (
                array.reshape(
                    field.shape
                ).copy()
            )

        return snapshot

    def to_manifest(
        self,
    ) -> dict[str, Any]:
        """Return a JSON-compatible archive manifest."""

        return {
            "total_nbytes": (
                self.total_nbytes
            ),
            "fields": [
                asdict(field)
                for field in self.fields
            ],
        }

    @classmethod
    def from_manifest(
        cls,
        manifest: Mapping[
            str,
            Any,
        ],
    ) -> SnapshotLayout:
        """Restore a layout from a saved manifest."""

        fields = tuple(
            ArraySpec(
                name=str(field["name"]),
                dtype=str(field["dtype"]),
                shape=tuple(
                    int(dimension)
                    for dimension
                    in field["shape"]
                ),
                offset=int(
                    field["offset"]
                ),
                nbytes=int(
                    field["nbytes"]
                ),
            )
            for field in manifest["fields"]
        )

        return cls(
            fields=fields,
            total_nbytes=int(
                manifest[
                    "total_nbytes"
                ]
            ),
        )
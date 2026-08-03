from typing import Any


class BaselineTimeSeries:
    """Store the complete history of multiple simulation variables.

    Each variable is stored as a Python list. New values are appended
    as the simulation advances through time.
    """

    def __init__(self, **initial_values: Any) -> None:
        self.data: dict[str, list[Any]] = {}

        for name, value in initial_values.items():
            self.data[name] = [value]

    def append(self, name: str, value: Any) -> None:
        """Append a new timestep value to an existing series."""
        self.data[name].append(value)

    def initial(self, name: str) -> Any:
        """Return the first stored value."""
        return self.data[name][0]

    def current(self, name: str) -> Any:
        """Return the most recently stored value."""
        return self.data[name][-1]

    def previous(self, name: str) -> Any:
        """Return the previous value, or the current value if none exists."""
        if len(self.data[name]) == 1:
            return self.data[name][-1]

        return self.data[name][-2]

    def historic(self, name: str) -> list[Any]:
        """Return the complete stored history."""
        return self.data[name]

    def length(self, name: str) -> int:
        """Return the number of stored timesteps."""
        return len(self.data[name])
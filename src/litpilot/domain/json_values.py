"""Reading JSON whose shape is not guaranteed: API responses and model replies.

`json.loads` gives untyped values. These helpers check each value's type where it is
read: a value of another type counts as missing, so a source that changes its format
gives a missing field instead of a crash deep in the code.
"""

from typing import cast


def at(value: object, *path: str) -> object:
    """value[path[0]][path[1]]..., or None as soon as a step is not an object or lacks
    the key."""
    for key in path:
        if not isinstance(value, dict):
            return None
        value = cast(dict[str, object], value).get(key)
    return value


def items(value: object) -> list[object]:
    """The elements of a JSON array; none if the value is not an array."""
    return list(cast(list[object], value)) if isinstance(value, list) else []


def objects(value: object) -> list[dict[str, object]]:
    """The elements of a JSON array that are objects."""
    return [cast(dict[str, object], v) for v in items(value) if isinstance(v, dict)]


def string(value: object) -> str | None:
    """The value if it is a string, else None."""
    return value if isinstance(value, str) else None


def strings(value: object) -> list[str]:
    """The strings of a JSON array."""
    return [v for v in items(value) if isinstance(v, str)]


def integer(value: object) -> int | None:
    """The value if it is an integer (not a boolean), else None."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None

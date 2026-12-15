import pytest

from litpilot.domain.json_values import at, integer, items, objects, string, strings


def test_at_follows_a_path_through_objects() -> None:
    data = {"a": {"b": {"c": "found"}}, "list": [1]}
    assert at(data, "a", "b", "c") == "found"
    assert at(data, "a", "b") == {"c": "found"}
    assert at(data) == data  # an empty path is the value itself


@pytest.mark.parametrize(
    ("value", "path"),
    [
        ({"a": 1}, ("b",)),  # missing key
        ({"a": 1}, ("a", "b")),  # a step that is not an object
        ({"a": [{"b": 1}]}, ("a", "b")),  # arrays are not searched
        (None, ("a",)),
        ("text", ("a",)),
    ],
)
def test_at_gives_none_when_a_step_is_missing_or_not_an_object(
    value: object, path: tuple[str, ...]
) -> None:
    assert at(value, *path) is None


def test_items_and_objects_keep_only_what_an_array_holds() -> None:
    assert items([1, "a", None]) == [1, "a", None]
    assert items({"a": 1}) == []
    assert items(None) == []
    assert items("abc") == []  # a string is not an array
    assert objects([{"a": 1}, 2, "x", {"b": 2}]) == [{"a": 1}, {"b": 2}]
    assert objects({"a": 1}) == []


def test_items_returns_a_copy() -> None:
    original = [1, 2]
    copied = items(original)
    copied.append(3)
    assert original == [1, 2]


def test_string_and_strings_keep_only_strings() -> None:
    assert string("a") == "a"
    assert string("") == ""
    assert string(3) is None
    assert string(None) is None
    assert strings(["a", 1, None, "b", ["c"]]) == ["a", "b"]
    assert strings("ab") == []


def test_integer_keeps_integers_but_not_booleans_or_floats() -> None:
    assert integer(2021) == 2021
    assert integer(0) == 0
    assert integer(True) is None
    assert integer(2021.0) is None
    assert integer("2021") is None

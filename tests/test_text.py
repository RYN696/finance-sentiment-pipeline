import pytest

from finsent.utils.text import comparable


@pytest.mark.parametrize("text, expected", [
    ("Sanofi’s Q2", "sanofi s q2"),        # a curly apostrophe must not glue the words together
    ("Moët Hennessy", "moet hennessy"),
    ("J&J's  shares!", "j j s shares"),
    ("", ""),
    (None, ""),
])
def test_comparable(text, expected):
    assert comparable(text) == expected

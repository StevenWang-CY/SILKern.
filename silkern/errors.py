"""The one exception SILKern raises on purpose."""

from __future__ import annotations


class SilkernError(ValueError):
    """An input, geometry, or runtime a function cannot work with.

    It is raised before any device work starts: a refused call can be fixed, a wrong
    address cannot.
    """

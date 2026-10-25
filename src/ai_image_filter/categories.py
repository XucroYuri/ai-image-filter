"""Classification categories used across the filter pipeline."""

from enum import StrEnum


class Category(StrEnum):
    """Destination categories for filtered images."""

    GRID = "grid"
    NO_PERSON = "no_person"
    MULTI = "multi"
    NOT_TIFA = "not_tifa"
    STRUCTURE = "structure"
    BAD_EYES = "bad_eyes"
    KEEP = "keep"
    UNREADABLE = "unreadable"

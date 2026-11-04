"""Text-only adapter contract and explicit native-label mapping."""
from typing import Protocol, TypedDict


class Entity(TypedDict):
    start: int
    end: int
    text: str
    label: str
    raw_label: str


class ModelUnavailableError(RuntimeError):
    """Missing library, installed pipeline, or local weights."""


class NERAdapter(Protocol):
    def predict(self, text: str) -> list[Entity]: ...

    def metadata(self) -> dict: ...


LABEL_MAP = {'PER': 'PERSON', 'PERSON': 'PERSON', 'ADDRESS': 'ADDRESS'}


def make_entity(text: str, start: int, end: int, raw_label: str) -> Entity:
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        raise ValueError(f'Invalid model span [{start}, {end}) for text of length {len(text)}')
    if not isinstance(raw_label, str) or not raw_label:
        raise ValueError('Model label must be a non-empty string')
    return Entity(start=start, end=end, text=text[start:end],
                  label=LABEL_MAP.get(raw_label, raw_label), raw_label=raw_label)

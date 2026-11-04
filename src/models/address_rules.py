"""Conservative Russian street-and-house baseline using only stdlib regexes.

Locality prefixes use the order region, city, street. No gazetteer, morphology,
or semantic address validation is performed. All offsets refer to the input.
"""

import re


_SPACE = r"[^\S\r\n]"
_SEPARATOR = rf"(?:{_SPACE}*,{_SPACE}*|{_SPACE}+)"
_PLACE_WORD = r"[А-ЯЁ][А-ЯЁа-яё]*(?:-[А-ЯЁа-яё]+)*"
_PLACE = rf"{_PLACE_WORD}(?:{_SPACE}+{_PLACE_WORD}){{0,2}}"
_REGION = (
    rf"(?:(?i:область|обл\.|край|республика|респ\.){_SPACE}+{_PLACE}"
    rf"|{_PLACE}{_SPACE}+(?i:область|обл\.|край|республика))"
)
_CITY = rf"(?i:город\b|г\.){_SPACE}*{_PLACE}"
_STREET_KIND = (
    r"(?i:(?:улица|проспект|пр-т|переулок|бульвар|б-р|шоссе|"
    r"набережная|проезд)\b|ул\.|просп\.|пер\.|бул\.|ш\.|наб\.)"
)
_STREET_WORD = (
    r"(?!(?i:дом|корпус|строение|квартира|улица|проспект|переулок)\b)"
    r"(?:[А-ЯЁа-яё]+(?:-[А-ЯЁа-яё]+)*|[0-9]+(?:-[А-ЯЁа-яё]+)?)"
)
_STREET = (
    rf"{_STREET_KIND}{_SPACE}*{_STREET_WORD}"
    rf"(?:{_SPACE}+{_STREET_WORD}){{0,5}}?"
)
_NUMBER = r"[0-9]+[А-ЯЁа-яё]?(?:[/-][0-9]+[А-ЯЁа-яё]?)?(?![\w/-])"
_HOUSE = rf"(?:(?i:дом\b|д\.){_SPACE}*)?{_NUMBER}"
_UNIT_NUMBER = rf"(?:{_NUMBER}|[А-ЯЁа-яё](?!\w))"
_CORPUS = rf"(?i:корпус\b|корп\.|к\.){_SPACE}*{_UNIT_NUMBER}"
_BUILDING = rf"(?i:строение\b|стр\.){_SPACE}*{_UNIT_NUMBER}"
_APARTMENT = rf"(?i:квартира\b|кв\.){_SPACE}*{_NUMBER}"
_ADDRESS = re.compile(
    rf"(?<!\w)(?:{_REGION}{_SEPARATOR})?"
    rf"(?:{_CITY}{_SEPARATOR})?{_STREET}{_SEPARATOR}{_HOUSE}"
    rf"(?:{_SEPARATOR}{_CORPUS})?"
    rf"(?:{_SEPARATOR}{_BUILDING})?"
    rf"(?:{_SEPARATOR}{_APARTMENT})?"
)


class AddressRulesAdapter:
    """Return non-overlapping ADDRESS spans without changing the input text."""

    def predict(self, text: str) -> list[dict]:
        return [
            {
                'start': match.start(),
                'end': match.end(),
                'text': match.group(),
                'label': 'ADDRESS',
                'raw_label': 'ADDRESS',
            }
            for match in _ADDRESS.finditer(text)
        ]

    def metadata(self) -> dict:
        return {
            'library_version': 'stdlib',
            'model_version': '1.0.0',
            'weights': None,
        }

"""Tamper-evident local records. Never persist private reasoning streams."""

from pathlib import Path
import json
from .graph import key, dump, require


class Journal:
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.last = ""
        if self.path:
            self.path.touch(exist_ok=False)

    def write(self, event, data):
        row = dict(event=event, data=data, previous=self.last)
        self.last = key(row)
        if self.path:
            with self.path.open("a", encoding="utf8") as f:
                print(dump(dict(row, digest=self.last)), file=f)


def read(path):
    last = ""
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            current = row.pop("digest")
            require(last == row["previous"] and current == key(row), "Journal mismatch")
            last = current
            yield row["event"], row["data"]

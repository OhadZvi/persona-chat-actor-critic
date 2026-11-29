"""Background sources: the LinkedIn profile and the personal summary in me/."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from persona.config import ME_DIR

SOURCE_FILES = ("linkedin.txt", "summary.txt")


@dataclass(frozen=True)
class Source:
    name: str
    text: str

    def numbered(self) -> str:
        """Each line prefixed with `name:lineno |` so claims can be traced to a line."""
        return "\n".join(
            f"{self.name}:{i} | {line}" if line.strip() else f"{self.name}:{i} |"
            for i, line in enumerate(self.text.splitlines(), start=1)
        )


@dataclass(frozen=True)
class Sources:
    files: tuple[Source, ...]

    def as_prompt_block(self) -> str:
        """The sources as one text block, line-numbered, each file wrapped in a <source> tag."""
        return "\n\n".join(
            f'<source name="{s.name}">\n{s.numbered()}\n</source>' for s in self.files
        )


def load_sources(directory: Path = ME_DIR) -> Sources:
    files = []
    for name in SOURCE_FILES:
        path = directory / name
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Background source {path} is empty")
        files.append(Source(name=name, text=text))
    return Sources(files=tuple(files))

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from pymatgen.core import Composition, Element

from .canonicalization import VOCABULARY_DIR

COMPOSITION_REGISTRY = VOCABULARY_DIR / "material_compositions.csv"


@dataclass(frozen=True)
class ElementComponent:
    symbol: str
    amount: float | None = None


@dataclass(frozen=True)
class MaterialComposition:
    material: str
    components: tuple[ElementComponent, ...]
    rule: str
    complete: bool

    @property
    def resolved(self) -> bool:
        return bool(self.components)


def element_metadata(symbol: str) -> dict[str, str]:
    element = Element(symbol)
    return {
        "symbol": element.symbol,
        "name": element.long_name,
        "atomic_number": str(element.Z),
    }


def _key(value: str) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def _parse_formula(value: str) -> tuple[ElementComponent, ...]:
    text = value.strip()
    if not text:
        return ()
    try:
        composition = Composition(text, strict=True)
    except (ValueError, TypeError):
        return ()
    components = [
        ElementComponent(symbol=symbol, amount=float(amount))
        for symbol, amount in composition.get_el_amt_dict().items()
    ]
    return tuple(sorted(components, key=lambda item: Element(item.symbol).Z))


def _parse_variable_formula(value: str) -> tuple[ElementComponent, ...]:
    """Recover element membership from formulas with x/y variable coefficients."""

    text = value.strip()
    tokens: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isupper():
            candidates = [char]
            if index + 1 < len(text) and text[index + 1].islower():
                candidates.insert(0, text[index : index + 2])
            matched = ""
            for candidate in candidates:
                try:
                    Element(candidate)
                except ValueError:
                    continue
                matched = candidate
                break
            if not matched:
                return ()
            tokens.append(matched)
            index += len(matched)
            continue
        number = re.match(r"\d+(?:\.\d+)?", text[index:])
        if number:
            tokens.append(number.group(0))
            index += len(number.group(0))
            continue
        if char in "xyz().":
            tokens.append(char)
            index += 1
            continue
        return ()
    symbols: list[str] = []
    for token in tokens:
        if not re.fullmatch(r"[A-Z][a-z]?", token):
            continue
        if token not in symbols:
            symbols.append(token)
    if not symbols or not any(token in {"x", "y", "z"} for token in tokens):
        return ()
    return tuple(
        ElementComponent(symbol=symbol)
        for symbol in sorted(symbols, key=lambda item: Element(item).Z)
    )


def _components_from_elements(value: str) -> tuple[ElementComponent, ...]:
    symbols = [part.strip() for part in value.split(";") if part.strip()]
    for symbol in symbols:
        Element(symbol)
    return tuple(
        ElementComponent(symbol=symbol)
        for symbol in sorted(set(symbols), key=lambda item: Element(item).Z)
    )


def _load_registry(path: Path) -> dict[str, MaterialComposition]:
    registry: dict[str, MaterialComposition] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            material = row.get("canonical_material", "").strip()
            if not material:
                continue
            formula = row.get("formula", "").strip()
            components = (
                _parse_formula(formula)
                if formula
                else _components_from_elements(row.get("elements", ""))
            )
            if not components:
                raise ValueError(f"Composition registry row has no valid elements: {material!r}")
            registry[_key(material)] = MaterialComposition(
                material=material,
                components=components,
                rule="composition_registry",
                complete=row.get("complete", "").strip().casefold() == "true",
            )
    return registry


def _strip_layer_qualifiers(value: str) -> str:
    text = value.strip()
    text = re.sub(r"^\d+(?:\.\d+)?\s*(?:nm|um|µm|μm)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(?:n|p)\+*\s*[- ]\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(?:a|sc|s)\s*-\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(?:poly|doped poly)\s*-?\s*", "", text, flags=re.IGNORECASE)
    return text.strip()


def _split_stack(value: str) -> list[str]:
    return [part.strip() for part in re.split(r"\s*(?:/|,|\band\b)\s*", value) if part.strip()]


class MaterialCompositionResolver:
    """Resolve explicit or curated material compositions without guessing."""

    def __init__(self, registry_path: Path | None = None) -> None:
        self.registry_path = registry_path or COMPOSITION_REGISTRY
        self._registry = _load_registry(self.registry_path)

    def resolve(self, material: str) -> MaterialComposition:
        source = str(material or "").strip()
        if not source:
            return MaterialComposition(source, (), "blank", False)

        registered = self._registry.get(_key(source))
        if registered:
            return MaterialComposition(
                source, registered.components, registered.rule, registered.complete
            )

        direct = _parse_formula(source)
        if direct:
            return MaterialComposition(source, direct, "explicit_formula", True)
        variable = _parse_variable_formula(source)
        if variable:
            return MaterialComposition(source, variable, "variable_formula", True)

        doped_match = re.fullmatch(r"([A-Z][a-z]?)\s*-doped\s+(.+)", source)
        if doped_match:
            base = self.resolve(doped_match.group(2))
            if base.resolved:
                return self._merge(
                    source, [self.resolve(doped_match.group(1)), base], "doped_material"
                )

        colon_match = re.fullmatch(r"(.+):([A-Z][a-z]?)", source)
        if colon_match:
            base = self.resolve(colon_match.group(1))
            dopant = self.resolve(colon_match.group(2))
            if base.resolved and dopant.resolved:
                return self._merge(source, [base, dopant], "doped_material")

        stripped = _strip_layer_qualifiers(source)
        if stripped != source:
            resolved = self.resolve(stripped)
            if resolved.resolved:
                return MaterialComposition(
                    source, resolved.components, "layer_qualifier_removed", resolved.complete
                )

        parts = _split_stack(source)
        if len(parts) > 1:
            resolved_parts = [self.resolve(part) for part in parts]
            if all(part.resolved for part in resolved_parts):
                return self._merge(source, resolved_parts, "material_stack")

        return MaterialComposition(source, (), "unresolved", False)

    @staticmethod
    def _merge(
        material: str,
        parts: list[MaterialComposition],
        rule: str,
    ) -> MaterialComposition:
        symbols = sorted(
            {component.symbol for part in parts for component in part.components},
            key=lambda symbol: Element(symbol).Z,
        )
        return MaterialComposition(
            material=material,
            components=tuple(ElementComponent(symbol=symbol) for symbol in symbols),
            rule=rule,
            complete=all(part.complete for part in parts),
        )

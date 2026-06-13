"""Sequence transformation utilities for sequence datasets.

This module provides data augmentation techniques and other sequence transformation
functions for preprocessing input sequences in chemistry ML datasets.

Primary focus: Data augmentation techniques for sequences.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable


__all__ = [
    "IdentityTransform",
    "CanonicalizeSmiles",
    "RandomizeSmiles",
    "StripStereochemistry",
    "CreateLargestFragment",
    "ValidateSmiles",
    "create_sequence_transform",
]


class IdentityTransform:
    """No-op sequence transform."""

    def __call__(self, value: str) -> str:
        return value

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> IdentityTransform:
        return cls()


class _RDKitTransformBase:
    """Base class for RDKit-backed SMILES transforms."""

    @staticmethod
    def _get_rdkit():
        try:
            from rdkit import Chem
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "RDKit is required for SMILES transforms. Install it with "
                "`conda install -c conda-forge rdkit` or an equivalent package."
            ) from exc
        return Chem


class ValidateSmiles(_RDKitTransformBase):
    """Validate a SMILES string."""

    def __call__(self, smiles: str) -> str:
        Chem = self._get_rdkit()

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")

        return smiles

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ValidateSmiles:
        return cls()


class CanonicalizeSmiles(_RDKitTransformBase):
    """Convert a SMILES string to its canonical RDKit representation."""

    def __init__(self, isomeric: bool = True) -> None:
        self.isomeric = isomeric

    def __call__(self, smiles: str) -> str:
        Chem = self._get_rdkit()
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=self.isomeric)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> CanonicalizeSmiles:
        return cls(isomeric=bool(config.get("isomeric", True)))


class RandomizeSmiles(_RDKitTransformBase):
    """Generate a randomized valid SMILES for the same molecule."""

    def __init__(self, isomeric: bool = True, kekule: bool = False) -> None:
        self.isomeric = isomeric
        self.kekule = kekule

    def __call__(self, smiles: str) -> str:
        Chem = self._get_rdkit()
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles
        return Chem.MolToSmiles(
            mol,
            canonical=False,
            doRandom=True,
            isomericSmiles=self.isomeric,
            kekuleSmiles=self.kekule,
        )

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> RandomizeSmiles:
        return cls(
            isomeric=bool(config.get("isomeric", True)),
            kekule=bool(config.get("kekule", False)),
        )


class StripStereochemistry(_RDKitTransformBase):
    """Remove stereochemical annotations from SMILES."""

    def __call__(self, smiles: str) -> str:
        Chem = self._get_rdkit()
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> StripStereochemistry:
        return cls()


class CreateLargestFragment(_RDKitTransformBase):
    """Keep only the largest fragment from a SMILES string."""

    def __init__(self, canonical: bool = True, isomeric: bool = True) -> None:
        self.canonical = canonical
        self.isomeric = isomeric

    def __call__(self, smiles: str) -> str:
        Chem = self._get_rdkit()
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles

        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if not frags:
            return smiles

        largest = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        return Chem.MolToSmiles(
            largest,
            canonical=self.canonical,
            isomericSmiles=self.isomeric,
        )

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> CreateLargestFragment:
        return cls(
            canonical=bool(config.get("canonical", True)),
            isomeric=bool(config.get("isomeric", True)),
        )


def create_sequence_transform(
    config: dict[str, Any],
) -> Callable[[str], str]:
    """Create a sequence transform from a configuration dictionary.

    Supported transform types:
    - identity
    - canonicalize_smiles
    - randomize_smiles
    - strip_stereo
    - largest_fragment
    """
    transform_type = config.get("type")
    if transform_type is None:
        raise ValueError("Transform config must contain a 'type' field.")

    if transform_type == "identity":
        return IdentityTransform.from_config(config)

    if transform_type == "canonicalize_smiles":
        return CanonicalizeSmiles.from_config(config)

    if transform_type == "randomize_smiles":
        return RandomizeSmiles.from_config(config)

    if transform_type == "strip_stereo":
        return StripStereochemistry.from_config(config)

    if transform_type == "largest_fragment":
        return CreateLargestFragment.from_config(config)

    if transform_type == "validate_smiles":
        return ValidateSmiles.from_config(config)

    raise ValueError(
        f"Unknown transform type '{transform_type}'. Supported types: "
        "'identity', 'canonicalize_smiles', 'randomize_smiles', "
        "'strip_stereo', 'largest_fragment'."
    )

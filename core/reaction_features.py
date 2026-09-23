"""Fixed chemical features for reaction and reagent encoders."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from .reagent_sentinels import none_category_from_key


def encode_drfp(
    reaction_smiles: Sequence[str],
    *,
    fingerprint_size: int = 2048,
    radius: int = 3,
) -> torch.Tensor:
    """Encode reaction SMILES as a dense float tensor of DRFP fingerprints."""
    if fingerprint_size <= 0:
        raise ValueError("fingerprint_size must be positive.")
    if radius < 0:
        raise ValueError("radius must be non-negative.")
    try:
        from drfp import DrfpEncoder
    except ImportError as exc:
        raise ImportError(
            "DRFP reaction encoding requires the `drfp` package. "
            "Install it in the training environment with `pip install drfp`."
        ) from exc

    reactions = [str(reaction).strip() for reaction in reaction_smiles]
    fingerprints = DrfpEncoder.encode(
        reactions,
        n_folded_length=int(fingerprint_size),
        radius=int(radius),
        show_progress_bar=False,
    )
    return torch.from_numpy(np.stack(fingerprints).astype(np.float32, copy=False))


def encode_morgan(
    smiles: Sequence[str],
    *,
    fingerprint_size: int = 2048,
    radius: int = 2,
    include_chirality: bool = True,
) -> torch.Tensor:
    """Encode SMILES as dense Morgan/ECFP fingerprints.

    Category-specific ``none::<category>`` inputs represent a condition with no
    reagent.  They bypass RDKit and receive an all-zero Morgan feature vector;
    callers still pass that vector through the normal reagent projection head.
    """
    if fingerprint_size <= 0:
        raise ValueError("fingerprint_size must be positive.")
    if radius < 0:
        raise ValueError("radius must be non-negative.")

    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=int(radius),
        fpSize=int(fingerprint_size),
        includeChirality=bool(include_chirality),
    )
    fingerprints = []
    for value in smiles:
        value = str(value).strip()
        if none_category_from_key(value) is not None:
            fingerprints.append(np.zeros(int(fingerprint_size), dtype=np.float32))
            continue
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(f"Invalid reagent SMILES for Morgan encoding: {value!r}")
        fingerprints.append(generator.GetFingerprintAsNumPy(molecule))
    return torch.from_numpy(np.stack(fingerprints).astype(np.float32, copy=False))

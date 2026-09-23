"""RXNFP compatibility helpers for modern Transformers releases.

The upstream ``rxnfp`` tokenizer subclasses an old ``BertTokenizer`` API that
is no longer compatible with Transformers 5.x.  This module implements the
same regex tokenization and BERT input construction without depending on the
``rxnfp`` Python package.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Sequence

import torch

from .reagent_sentinels import none_category_from_key


SMILES_TOKEN_PATTERN = re.compile(
    r"(\%\([0-9]{3}\)|\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\|"
    r"|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>>?|\*|\$|\%[0-9]{2}|[0-9])"
)


class RXNFPTokenizer:
    """Minimal batch tokenizer matching RXNFP's ``SmilesTokenizer``."""

    def __init__(self, vocab_file: str):
        if not os.path.isfile(vocab_file):
            raise FileNotFoundError(f"RXNFP vocabulary not found: {vocab_file}")
        with open(vocab_file, "r", encoding="utf-8") as handle:
            self.vocab_list = [line.rstrip("\n\r") for line in handle]
        self.vocab = {token: index for index, token in enumerate(self.vocab_list)}
        for special_token in ("[PAD]", "[UNK]", "[CLS]", "[SEP]"):
            if special_token not in self.vocab:
                raise ValueError(f"RXNFP vocabulary is missing {special_token!r}.")
        self.pad_token_id = self.vocab["[PAD]"]
        self.unk_token_id = self.vocab["[UNK]"]
        self.cls_token_id = self.vocab["[CLS]"]
        self.sep_token_id = self.vocab["[SEP]"]

    @classmethod
    def from_pretrained(cls, model_path: str) -> "RXNFPTokenizer":
        return cls(os.path.join(os.fspath(model_path), "vocab.txt"))

    def tokenize(self, reaction_smiles: str) -> List[str]:
        text = str(reaction_smiles).strip()
        # Condition sentinels are metadata rather than SMILES.  Treat an absent
        # condition as an empty chemical sequence instead of partially matching
        # tokens such as ``n`` and ``:`` from ``none::ligand``.
        if none_category_from_key(text) is not None:
            return []
        return SMILES_TOKEN_PATTERN.findall(text)

    def _encode(self, reaction_smiles: str, max_length: int, truncation: bool) -> List[int]:
        token_ids = [
            self.vocab.get(token, self.unk_token_id)
            for token in self.tokenize(reaction_smiles)
        ]
        token_ids = [self.cls_token_id, *token_ids, self.sep_token_id]
        if len(token_ids) > max_length:
            if not truncation:
                raise ValueError(
                    f"RXNFP sequence length {len(token_ids)} exceeds max_length={max_length}."
                )
            token_ids = token_ids[:max_length]
            token_ids[-1] = self.sep_token_id
        return token_ids

    def __call__(
        self,
        texts: Sequence[str] | str,
        *,
        max_length: int = 512,
        padding: bool | str = True,
        truncation: bool = True,
        return_tensors: str = "pt",
        **_: object,
    ) -> Dict[str, torch.Tensor]:
        if return_tensors != "pt":
            raise ValueError("RXNFPTokenizer currently supports return_tensors='pt' only.")
        if max_length <= 0:
            raise ValueError("max_length must be positive.")
        if isinstance(texts, str):
            texts = [texts]
        encoded = [self._encode(text, int(max_length), bool(truncation)) for text in texts]
        if not encoded:
            empty = torch.empty((0, 0), dtype=torch.long)
            return {
                "input_ids": empty,
                "attention_mask": empty.clone(),
                "token_type_ids": empty.clone(),
            }

        if padding == "max_length":
            padded_length = int(max_length)
        elif padding:
            padded_length = max(len(token_ids) for token_ids in encoded)
        else:
            lengths = {len(token_ids) for token_ids in encoded}
            if len(lengths) != 1:
                raise ValueError("Batch tensor conversion requires padding for unequal lengths.")
            padded_length = lengths.pop()

        input_ids = torch.full(
            (len(encoded), padded_length),
            self.pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros_like(input_ids)
        for row, token_ids in enumerate(encoded):
            length = min(len(token_ids), padded_length)
            input_ids[row, :length] = torch.tensor(token_ids[:length], dtype=torch.long)
            attention_mask[row, :length] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": torch.zeros_like(input_ids),
        }

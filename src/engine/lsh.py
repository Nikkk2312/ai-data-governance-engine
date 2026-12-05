"""Locality-Sensitive Hashing (LSH): approximate nearest neighbour search for fast dedup at scale."""

from __future__ import annotations

import hashlib
from collections import defaultdict

import pandas as pd

from engine.columns import is_derived, is_filled, is_text_column
from engine.columns import text as _text


def _index_label(idx):
    """An index label as a plain value: a whole number stays a number, anything else becomes text."""
    try:
        if isinstance(idx, bool):
            return str(idx)
        if float(idx) == int(idx):
            return int(idx)
    except (TypeError, ValueError, OverflowError):
        pass
    return str(idx)


class MinHashSignature:
    """MinHash signature for a set of shingles."""

    def __init__(self, num_hashes: int = 100):
        self.num_hashes = num_hashes
        self._hash_funcs = [(i * 7 + 3, i * 11 + 7) for i in range(num_hashes)]

    def compute(self, shingles: set[str]) -> list[int]:
        """Compute MinHash signature from a set of shingles."""
        if not shingles:
            return [0] * self.num_hashes

        # Each shingle is hashed once and reused for every hash function
        hashes = [int(hashlib.md5(shingle.encode()).hexdigest(), 16) for shingle in shingles]
        modulus = 2**31 - 1
        return [min((a * h + b) % modulus for h in hashes) for a, b in self._hash_funcs]


class LSHIndex:
    """LSH index for fast approximate nearest neighbor search.

    Record ids are the DataFrame's index labels (whole numbers stay numbers,
    other labels are kept as text). When labels repeat, row positions are used.
    """

    def __init__(self, num_bands: int = 20, rows_per_band: int = 5):
        self.num_bands = num_bands
        self.rows_per_band = rows_per_band
        self.num_hashes = num_bands * rows_per_band
        self.minhash = MinHashSignature(self.num_hashes)
        self.buckets: list[dict[int, list]] = [defaultdict(list) for _ in range(num_bands)]
        self.signatures: dict = {}
        self.records: dict = {}
        self._order: dict = {}  # record id -> the order it was indexed in

    def clear(self) -> None:
        """Empty the index."""
        self.buckets = [defaultdict(list) for _ in range(self.num_bands)]
        self.signatures = {}
        self.records = {}
        self._order = {}

    def _band_hashes(self, signature: list[int]) -> list[int]:
        return [
            hash(tuple(signature[band * self.rows_per_band:(band + 1) * self.rows_per_band]))
            for band in range(self.num_bands)
        ]

    def index_record(self, record_id, text: str):
        """Add a record to the LSH index. Indexing an id again replaces its earlier entry."""
        if record_id in self.signatures:
            for band_idx, band_hash in enumerate(self._band_hashes(self.signatures[record_id])):
                bucket = self.buckets[band_idx].get(band_hash)
                if bucket and record_id in bucket:
                    bucket.remove(record_id)

        shingles = self._shinglize(text)
        signature = self.minhash.compute(shingles)
        self.signatures[record_id] = signature
        self._order.setdefault(record_id, len(self._order))

        # Hash each band
        for band_idx, band_hash in enumerate(self._band_hashes(signature)):
            self.buckets[band_idx][band_hash].append(record_id)

    def index_dataframe(self, df: pd.DataFrame, fields: list[str] = None) -> dict:
        """Index all records in a DataFrame. The index is rebuilt from scratch on every call."""
        if fields is None:
            fields = self._find_text_fields(df)
        used = [f for f in fields if f in df.columns and not isinstance(df[f], pd.DataFrame)]

        self.clear()
        labels = list(df.index) if df.index.is_unique else list(range(len(df)))

        indexed = 0
        for label, record in zip(labels, df[used].to_dict("records") if used else [{}] * len(df)):
            text_parts = [_text(record[f]).lower() for f in used if is_filled(record[f])]

            if text_parts:
                record_id = _index_label(label)
                self.index_record(record_id, " ".join(text_parts))
                # Missing values are stored as None so the record stays valid JSON
                self.records[record_id] = {f: (record[f] if is_filled(record[f]) else None) for f in used}
                indexed += 1

        return {
            "indexed_records": indexed,
            "total_records": len(df),
            "fields_used": fields,
            "num_bands": self.num_bands,
            "rows_per_band": self.rows_per_band,
        }

    def find_candidates(self, record_id) -> set:
        """Find candidate matches for a record using LSH."""
        if record_id not in self.signatures:
            return set()

        candidates = set()
        for band_idx, band_hash in enumerate(self._band_hashes(self.signatures[record_id])):
            for other_id in self.buckets[band_idx].get(band_hash, []):
                if other_id != record_id:
                    candidates.add(other_id)

        return candidates

    def find_all_candidate_pairs(self) -> list[tuple]:
        """Find all candidate duplicate pairs as (id_a, id_b, similarity), most similar first."""
        pairs = set()

        for record_id in self.signatures:
            for candidate_id in self.find_candidates(record_id):
                # Ordered by when each record was indexed, so ids of mixed types can be paired
                first, second = sorted((record_id, candidate_id), key=lambda rid: self._order.get(rid, 0))
                pairs.add((first, second))

        results = [(a, b, self._jaccard_similarity(a, b)) for a, b in pairs]
        results.sort(key=lambda x: (-x[2], self._order.get(x[0], 0), self._order.get(x[1], 0)))
        return results

    def find_similar(self, text: str, top_n: int = 10) -> list[dict]:
        """Find records similar to the given text."""
        query = _text(text)
        if not query:
            return []
        shingles = self._shinglize(query)
        signature = self.minhash.compute(shingles)

        candidates = set()
        for band_idx, band_hash in enumerate(self._band_hashes(signature)):
            for record_id in self.buckets[band_idx].get(band_hash, []):
                candidates.add(record_id)

        # Compute similarity for candidates
        results = []
        for record_id in candidates:
            other_sig = self.signatures[record_id]
            sim = sum(1 for a, b in zip(signature, other_sig) if a == b) / len(signature)
            results.append({
                "record_id": record_id,
                "similarity": round(sim, 4),
                "data": self.records.get(record_id, {}),
            })

        results.sort(key=lambda x: -x["similarity"])
        return results[:top_n]

    def _jaccard_similarity(self, id_a, id_b) -> float:
        """Estimate Jaccard similarity from MinHash signatures."""
        sig_a = self.signatures.get(id_a, [])
        sig_b = self.signatures.get(id_b, [])
        if not sig_a or not sig_b:
            return 0.0
        matches = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
        return round(matches / len(sig_a), 4)

    def _shinglize(self, text: str, k: int = 3) -> set[str]:
        """Create k-shingles from text."""
        text = _text(text).lower()
        if not text:
            return set()
        if len(text) < k:
            return {text}
        return {text[i:i+k] for i in range(len(text) - k + 1)}

    def _find_text_fields(self, df: pd.DataFrame) -> list[str]:
        """Find text fields suitable for LSH indexing.

        Columns this engine added (email_category, title_seniority) are left
        out: they hold the same few labels on every record and would make
        unrelated records look alike.
        """
        priority_keywords = ["email", "name", "company", "title", "domain"]
        source = [c for c in df.columns if not is_derived(c)]
        fields = []
        for keyword in priority_keywords:
            for col in source:
                if keyword in str(col).lower() and col not in fields:
                    fields.append(col)
        if fields:
            return fields[:5]
        return [c for c in source if not isinstance(df[c], pd.DataFrame) and is_text_column(df[c])][:3]

    def get_stats(self) -> dict:
        return {
            "indexed_records": len(self.signatures),
            "num_bands": self.num_bands,
            "rows_per_band": self.rows_per_band,
            "total_hashes": self.num_hashes,
            "approximate_threshold": round((1 / self.num_bands) ** (1 / self.rows_per_band), 3),
        }

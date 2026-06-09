"""Locality-Sensitive Hashing (LSH) — approximate nearest neighbor for fast dedup at scale."""

from __future__ import annotations

import hashlib
from collections import defaultdict

import pandas as pd


class MinHashSignature:
    """MinHash signature for a set of shingles."""

    def __init__(self, num_hashes: int = 100):
        self.num_hashes = num_hashes
        self._hash_funcs = [(i * 7 + 3, i * 11 + 7) for i in range(num_hashes)]

    def compute(self, shingles: set[str]) -> list[int]:
        """Compute MinHash signature from a set of shingles."""
        if not shingles:
            return [0] * self.num_hashes

        signature = []
        for a, b in self._hash_funcs:
            min_hash = float('inf')
            for shingle in shingles:
                h = int(hashlib.md5(shingle.encode()).hexdigest(), 16)
                hash_val = (a * h + b) % (2**31 - 1)
                min_hash = min(min_hash, hash_val)
            signature.append(min_hash)

        return signature


class LSHIndex:
    """LSH index for fast approximate nearest neighbor search."""

    def __init__(self, num_bands: int = 20, rows_per_band: int = 5):
        self.num_bands = num_bands
        self.rows_per_band = rows_per_band
        self.num_hashes = num_bands * rows_per_band
        self.minhash = MinHashSignature(self.num_hashes)
        self.buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(num_bands)]
        self.signatures: dict[int, list[int]] = {}
        self.records: dict[int, dict] = {}

    def index_record(self, record_id: int, text: str):
        """Add a record to the LSH index."""
        shingles = self._shinglize(text)
        signature = self.minhash.compute(shingles)
        self.signatures[record_id] = signature

        # Hash each band
        for band_idx in range(self.num_bands):
            start = band_idx * self.rows_per_band
            end = start + self.rows_per_band
            band_hash = hash(tuple(signature[start:end]))
            self.buckets[band_idx][band_hash].append(record_id)

    def index_dataframe(self, df: pd.DataFrame, fields: list[str] = None) -> dict:
        """Index all records in a DataFrame."""
        if fields is None:
            fields = self._find_text_fields(df)

        indexed = 0
        for idx, row in df.iterrows():
            text_parts = []
            for field in fields:
                if field in df.columns:
                    val = row.get(field)
                    if pd.notna(val):
                        text_parts.append(str(val).lower().strip())

            if text_parts:
                combined = " ".join(text_parts)
                self.index_record(int(idx), combined)
                self.records[int(idx)] = {f: row.get(f) for f in fields if f in df.columns}
                indexed += 1

        return {
            "indexed_records": indexed,
            "total_records": len(df),
            "fields_used": fields,
            "num_bands": self.num_bands,
            "rows_per_band": self.rows_per_band,
        }

    def find_candidates(self, record_id: int) -> set[int]:
        """Find candidate matches for a record using LSH."""
        if record_id not in self.signatures:
            return set()

        signature = self.signatures[record_id]
        candidates = set()

        for band_idx in range(self.num_bands):
            start = band_idx * self.rows_per_band
            end = start + self.rows_per_band
            band_hash = hash(tuple(signature[start:end]))

            for other_id in self.buckets[band_idx][band_hash]:
                if other_id != record_id:
                    candidates.add(other_id)

        return candidates

    def find_all_candidate_pairs(self) -> list[tuple[int, int, float]]:
        """Find all candidate duplicate pairs."""
        pairs = set()

        for record_id in self.signatures:
            candidates = self.find_candidates(record_id)
            for candidate_id in candidates:
                pair = (min(record_id, candidate_id), max(record_id, candidate_id))
                if pair not in pairs:
                    similarity = self._jaccard_similarity(record_id, candidate_id)
                    pairs.add(pair)

        # Return sorted by similarity
        results = [(a, b, self._jaccard_similarity(a, b)) for a, b in pairs]
        results.sort(key=lambda x: -x[2])
        return results

    def find_similar(self, text: str, top_n: int = 10) -> list[dict]:
        """Find records similar to the given text."""
        shingles = self._shinglize(text)
        signature = self.minhash.compute(shingles)

        candidates = set()
        for band_idx in range(self.num_bands):
            start = band_idx * self.rows_per_band
            end = start + self.rows_per_band
            band_hash = hash(tuple(signature[start:end]))

            for record_id in self.buckets[band_idx][band_hash]:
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

    def _jaccard_similarity(self, id_a: int, id_b: int) -> float:
        """Estimate Jaccard similarity from MinHash signatures."""
        sig_a = self.signatures.get(id_a, [])
        sig_b = self.signatures.get(id_b, [])
        if not sig_a or not sig_b:
            return 0.0
        matches = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
        return round(matches / len(sig_a), 4)

    def _shinglize(self, text: str, k: int = 3) -> set[str]:
        """Create k-shingles from text."""
        text = text.lower().strip()
        if len(text) < k:
            return {text}
        return {text[i:i+k] for i in range(len(text) - k + 1)}

    def _find_text_fields(self, df: pd.DataFrame) -> list[str]:
        """Find text fields suitable for LSH indexing."""
        priority_keywords = ["email", "name", "company", "title", "domain"]
        fields = []
        for keyword in priority_keywords:
            for col in df.columns:
                if keyword in col.lower() and col not in fields:
                    fields.append(col)
        return fields[:5] if fields else list(df.select_dtypes(include=["object"]).columns[:3])

    def get_stats(self) -> dict:
        return {
            "indexed_records": len(self.signatures),
            "num_bands": self.num_bands,
            "rows_per_band": self.rows_per_band,
            "total_hashes": self.num_hashes,
            "approximate_threshold": round((1 / self.num_bands) ** (1 / self.rows_per_band), 3),
        }

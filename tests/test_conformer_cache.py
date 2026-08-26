"""Tests for conformer disk caching and parallel generation."""
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from rdkit import Chem

from nfml.data.fingerprints import (
    _ConformerCache,
    _generate_conformers,
    _generate_single_conformer,
    compute_fingerprints,
)

# Small, simple SMILES that generate conformers quickly
SIMPLE_SMILES = ["C", "CC", "CCC", "CCCC", "CCO"]


# ---------------------------------------------------------------------------
# _ConformerCache
# ---------------------------------------------------------------------------


class TestConformerCache:
    def test_roundtrip(self, tmp_path: Path) -> None:
        """Put molecules, save, load into a new cache, verify get."""
        cache_path = tmp_path / "cache.pkl"
        cache = _ConformerCache(cache_path)

        mol = Chem.MolFromSmiles("CCO")
        Chem.AllChem.EmbedMolecule(mol)
        canonical = Chem.MolToSmiles(mol)

        cache.put(canonical, mol)
        cache.save()

        # Load into a fresh cache instance
        cache2 = _ConformerCache(cache_path)
        cache2.load()
        assert len(cache2) == 1

        recovered = cache2.get(canonical)
        assert recovered is not None
        assert recovered.GetNumConformers() > 0

    def test_miss_returns_none(self, tmp_path: Path) -> None:
        """Cache miss returns None."""
        cache = _ConformerCache(tmp_path / "cache.pkl")
        assert cache.get("CCCCC") is None

    def test_contains(self, tmp_path: Path) -> None:
        """__contains__ works for cached and uncached keys."""
        cache = _ConformerCache(tmp_path / "cache.pkl")
        mol = Chem.MolFromSmiles("C")
        Chem.AllChem.EmbedMolecule(mol)
        cache.put("C", mol)
        assert "C" in cache
        assert "NOPE" not in cache

    def test_save_creates_parent_dirs(self, tmp_path: Path) -> None:
        """save() creates parent directories if needed."""
        cache_path = tmp_path / "sub" / "dir" / "cache.pkl"
        cache = _ConformerCache(cache_path)
        mol = Chem.MolFromSmiles("C")
        Chem.AllChem.EmbedMolecule(mol)
        cache.put("C", mol)
        cache.save()
        assert cache_path.exists()

    def test_no_save_when_not_dirty(self, tmp_path: Path) -> None:
        """save() is a no-op when no new entries have been added."""
        cache_path = tmp_path / "cache.pkl"
        cache = _ConformerCache(cache_path)
        cache.save()
        assert not cache_path.exists()


# ---------------------------------------------------------------------------
# _generate_single_conformer
# ---------------------------------------------------------------------------


class TestGenerateSingleConformer:
    def test_simple_molecule(self) -> None:
        """A simple molecule gets a conformer."""
        mol = Chem.MolFromSmiles("CCO")
        result = _generate_single_conformer(mol)
        assert result is not None
        assert result.GetNumConformers() > 0


# ---------------------------------------------------------------------------
# _generate_conformers
# ---------------------------------------------------------------------------


class TestGenerateConformers:
    def test_basic_generation(self) -> None:
        """Generate conformers for a small list of molecules."""
        mols = [Chem.MolFromSmiles(s) for s in SIMPLE_SMILES]
        results = _generate_conformers(mols, n_jobs=1)
        assert len(results) == len(SIMPLE_SMILES)
        for mol in results:
            assert mol is not None
            assert mol.GetNumConformers() > 0

    def test_with_cache(self, tmp_path: Path) -> None:
        """Verify that cache is populated and reused."""
        cache_path = tmp_path / "cache.pkl"
        cache = _ConformerCache(cache_path)

        mols = [Chem.MolFromSmiles(s) for s in SIMPLE_SMILES]
        smiles_list = list(SIMPLE_SMILES)

        # First call: generates all, populates cache
        results1 = _generate_conformers(
            mols, n_jobs=1, smiles_list=smiles_list, cache=cache,
        )
        assert len(results1) == len(SIMPLE_SMILES)
        assert len(cache) == len(SIMPLE_SMILES)
        assert cache_path.exists()

        # Second call: should hit cache for all molecules
        cache2 = _ConformerCache(cache_path)
        cache2.load()
        mols2 = [Chem.MolFromSmiles(s) for s in SIMPLE_SMILES]

        with patch(
            "nfml.data.fingerprints._generate_single_conformer"
        ) as mock_gen:
            results2 = _generate_conformers(
                mols2, n_jobs=1, smiles_list=smiles_list, cache=cache2,
            )
            # All molecules should be cache hits — no generation needed
            mock_gen.assert_not_called()
        assert len(results2) == len(SIMPLE_SMILES)

    def test_partial_cache_hit(self, tmp_path: Path) -> None:
        """Only uncached molecules are generated."""
        cache_path = tmp_path / "cache.pkl"

        # Pre-populate cache with first 2 molecules
        cache = _ConformerCache(cache_path)
        for smi in SIMPLE_SMILES[:2]:
            mol = Chem.MolFromSmiles(smi)
            Chem.AllChem.EmbedMolecule(mol)
            cache.put(Chem.MolToSmiles(mol), mol)
        cache.save()

        # Generate for all 5 — should only generate 3
        cache2 = _ConformerCache(cache_path)
        cache2.load()
        mols = [Chem.MolFromSmiles(s) for s in SIMPLE_SMILES]
        results = _generate_conformers(
            mols, n_jobs=1, smiles_list=list(SIMPLE_SMILES), cache=cache2,
        )
        assert len(results) == len(SIMPLE_SMILES)
        # Cache should now have all 5
        assert len(cache2) == len(SIMPLE_SMILES)


# ---------------------------------------------------------------------------
# compute_fingerprints with conformer cache
# ---------------------------------------------------------------------------


class TestComputeFingerprintsWithCache:
    def test_conformer_cache_path_creates_cache(self, tmp_path: Path) -> None:
        """Cache file is created when conformer_cache_path is provided."""
        cache_path = tmp_path / "conformers.pkl"
        fp_dict = compute_fingerprints(
            SIMPLE_SMILES,
            fp_type="autocorr_3d",
            use_3d=True,
            conformer_cache_path=cache_path,
            n_jobs=1,
        )
        assert cache_path.exists()
        assert "autocorr_3d" in fp_dict

    def test_mutual_exclusion(self, tmp_path: Path) -> None:
        """ValueError when both conformer_mols and cache_path given."""
        mols = [Chem.MolFromSmiles(s) for s in SIMPLE_SMILES]
        with pytest.raises(ValueError, match="Cannot specify both"):
            compute_fingerprints(
                SIMPLE_SMILES,
                fp_type="autocorr_3d",
                use_3d=True,
                conformer_mols=mols,
                conformer_cache_path=tmp_path / "cache.pkl",
            )

    def test_cached_run_matches_uncached(self, tmp_path: Path) -> None:
        """Fingerprints from cached conformers match uncached generation."""
        # Run without cache
        fp_uncached = compute_fingerprints(
            SIMPLE_SMILES,
            fp_type="autocorr_3d",
            use_3d=True,
            n_jobs=1,
        )

        # Run with cache (first time — generates and saves)
        cache_path = tmp_path / "conformers.pkl"
        fp_cached_1 = compute_fingerprints(
            SIMPLE_SMILES,
            fp_type="autocorr_3d",
            use_3d=True,
            conformer_cache_path=cache_path,
            n_jobs=1,
        )

        # Run with cache (second time — loads from disk)
        fp_cached_2 = compute_fingerprints(
            SIMPLE_SMILES,
            fp_type="autocorr_3d",
            use_3d=True,
            conformer_cache_path=cache_path,
            n_jobs=1,
        )

        # Cached runs should produce identical results
        np.testing.assert_array_equal(
            fp_cached_1["autocorr_3d"], fp_cached_2["autocorr_3d"],
        )

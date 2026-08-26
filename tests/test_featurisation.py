"""Tests for SMILES-to-graph featurisation."""
import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from nfml.data import featurisation


class TestCreateGraphDatasetAlignment:
    """Regression test for H1 — duplicate SMILES with mixed parse success."""

    def test_duplicate_smiles_with_failed_first_row(self, monkeypatch):
        """Surviving graph carries the second row's prop, not the dropped row's."""
        df = pd.DataFrame(
            {"SMILES": ["S", "S"], "PROP": [100.0, 200.0]}
        )

        def fake_smiles_to_graph(smiles_list):
            # First row fails to parse, second row succeeds.
            assert smiles_list == ["S", "S"]
            good = Data(
                x=torch.zeros((1, 4), dtype=torch.float32),
                edge_index=torch.zeros((2, 0), dtype=torch.long),
                edge_attr=torch.zeros((0, 3), dtype=torch.float32),
                smiles="S",
            )
            return [None, good]

        monkeypatch.setattr(
            featurisation, "smiles_to_graph_data_list", fake_smiles_to_graph
        )

        result = featurisation.create_graph_dataset(
            df, prop_col="PROP", task_type="regression"
        )

        assert len(result) == 1
        assert float(result[0].prop) == pytest.approx(200.0)

    def test_duplicate_smiles_both_parse(self, monkeypatch):
        """When both duplicates parse, each graph keeps its own prop."""
        df = pd.DataFrame(
            {"SMILES": ["S", "S"], "PROP": [100.0, 200.0]}
        )

        def fake_smiles_to_graph(smiles_list):
            graphs = []
            for _ in smiles_list:
                graphs.append(Data(
                    x=torch.zeros((1, 4), dtype=torch.float32),
                    edge_index=torch.zeros((2, 0), dtype=torch.long),
                    edge_attr=torch.zeros((0, 3), dtype=torch.float32),
                    smiles="S",
                ))
            return graphs

        monkeypatch.setattr(
            featurisation, "smiles_to_graph_data_list", fake_smiles_to_graph
        )

        result = featurisation.create_graph_dataset(
            df, prop_col="PROP", task_type="regression"
        )

        assert len(result) == 2
        props = [float(d.prop) for d in result]
        assert props == [100.0, 200.0]

    def test_length_mismatch_raises(self, monkeypatch):
        """RuntimeError if the graph list length differs from the DataFrame."""
        df = pd.DataFrame(
            {"SMILES": ["S", "S"], "PROP": [1.0, 2.0]}
        )

        def fake_smiles_to_graph(smiles_list):
            return []  # wrong length

        monkeypatch.setattr(
            featurisation, "smiles_to_graph_data_list", fake_smiles_to_graph
        )

        with pytest.raises(RuntimeError, match="positional alignment broken"):
            featurisation.create_graph_dataset(
                df, prop_col="PROP", task_type="regression"
            )

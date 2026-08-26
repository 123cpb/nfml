"""Tests for the VAE: featurisation, training steps, k-fold, and bundles.

Generation is half of this package's remit, so the VAE path is covered here
end to end: featurisation shapes, the loss, a training step, k-fold, and the
bundle round-trip.
"""
import numpy as np
import pandas as pd
import pytest
import torch
from rdkit import Chem

from nfml.data.vae_featurisation import coders, vae_featurise
from nfml.models.config import VAEConfig
from nfml.models.vae import VAE
from nfml.train.engine import vae_loss, vae_train_step, vae_val_step
from nfml.train.kfold import train_vae_final_model, train_vae_kfold
from nfml.utils.io import load_model_bundle, save_model_bundle

SMILES = [
    "CCO", "c1ccccc1", "CCN", "CC(=O)O", "CCCC", "c1ccncc1",
    "CCOC", "CC(C)O", "CCCCO", "c1ccccc1C", "CCCN", "CC(=O)N",
]


@pytest.fixture(scope="module")
def featurised():
    """Featurise a small molecule set once for the whole module."""
    df = pd.DataFrame({"SMILES": SMILES})
    df["RDKIT_MOL"] = [Chem.MolFromSmiles(s) for s in SMILES]
    df["LENGTH"] = [m.GetNumAtoms() for m in df["RDKIT_MOL"]]
    atom_encoder, atom_decoder, bond_encoder, bond_decoder = coders(
        df["RDKIT_MOL"].tolist()
    )
    max_length = int(df["LENGTH"].max())
    data_list, row_dim, col_dim, out_dim, atom_labels = vae_featurise(
        df, bond_encoder, max_length=max_length
    )
    return {
        "df": df, "data_list": data_list, "row_dim": row_dim,
        "col_dim": col_dim, "out_dim": out_dim, "atom_labels": atom_labels,
        "atom_encoder": atom_encoder, "atom_decoder": atom_decoder,
        "bond_encoder": bond_encoder, "bond_decoder": bond_decoder,
        "max_length": max_length,
    }


class TestCoders:
    def test_returns_four_maps(self, featurised):
        assert len(coders(featurised["df"]["RDKIT_MOL"].tolist())) == 4

    def test_atom_encoder_includes_padding(self, featurised):
        """Atomic number 0 is reserved for padding and must be present."""
        assert 0 in featurised["atom_encoder"]

    def test_encoder_decoder_are_inverse(self, featurised):
        enc, dec = featurised["atom_encoder"], featurised["atom_decoder"]
        for atomic_num, idx in enc.items():
            assert dec[idx] == atomic_num

    def test_covers_elements_present(self, featurised):
        """Every element in the input appears in the encoder."""
        present = {
            atom.GetAtomicNum()
            for mol in featurised["df"]["RDKIT_MOL"]
            for atom in mol.GetAtoms()
        }
        assert present.issubset(set(featurised["atom_encoder"]))


class TestVaeFeaturise:
    def test_return_contract(self, featurised):
        """Returns (data_list, row_dim, col_dim, out_dim, atom_labels).

        Order matters: callers unpack this positionally, and getting it wrong
        produces a silent shape mismatch rather than an error.
        """
        assert len(featurised["data_list"]) == len(SMILES)
        for key in ("row_dim", "col_dim", "out_dim"):
            assert isinstance(featurised[key], int) and featurised[key] > 0
        assert isinstance(featurised["atom_labels"], list)

    def test_row_dim_is_max_length(self, featurised):
        assert featurised["row_dim"] == featurised["max_length"]

    def test_tensor_shapes_are_uniform(self, featurised):
        shapes = {tuple(t.shape) for t in featurised["data_list"]}
        assert len(shapes) == 1, f"ragged tensors: {shapes}"

    def test_out_dim_matches_flattened_size(self, featurised):
        """out_dim is the flattened per-molecule size the VAE consumes."""
        assert featurised["out_dim"] == featurised["row_dim"] * featurised["col_dim"]

    def test_atom_labels_sorted_and_include_padding(self, featurised):
        labels = featurised["atom_labels"]
        assert labels == sorted(labels)
        assert 0 in labels

    def test_no_torch_geometric_import(self):
        """The VAE half must not pull in torch_geometric."""
        import ast

        import nfml.data.vae_featurisation as mod

        tree = ast.parse(open(mod.__file__).read())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert "torch_geometric" not in imported


class TestVaeModel:
    def test_forward_shapes(self, featurised):
        out_dim = featurised["out_dim"]
        vae = VAE(x_dim=out_dim, h_dim1=64, h_dim2=32, z_dim=8)
        batch = torch.stack(featurised["data_list"][:4])
        recon, mu, log_var = vae(batch, out_dim, return_logits=True)
        assert recon.shape == (4, out_dim)
        assert mu.shape == (4, 8)
        assert log_var.shape == (4, 8)

    def test_model_family(self, featurised):
        assert VAE(x_dim=featurised["out_dim"]).model_family == "vae"

    def test_decoder_output_size(self, featurised):
        vae = VAE(x_dim=featurised["out_dim"], z_dim=8)
        out = vae.decoder(torch.randn(5, 8))
        assert out.shape == (5, featurised["out_dim"])


class TestVaeLoss:
    def test_returns_scalar(self, featurised):
        out_dim = featurised["out_dim"]
        recon = torch.randn(3, out_dim)
        x = torch.stack(featurised["data_list"][:3])
        mu = torch.zeros(3, 8)
        log_var = torch.zeros(3, 8)
        assert vae_loss(recon, x, mu, log_var, out_dim).dim() == 0

    def test_kl_term_is_zero_at_standard_normal(self, featurised):
        """With mu=0 and log_var=0 the KL term vanishes, leaving only BCE."""
        out_dim = featurised["out_dim"]
        recon = torch.zeros(2, out_dim)
        x = torch.zeros(2, out_dim)
        zero = torch.zeros(2, 4)
        loss = vae_loss(recon, x, zero, zero, out_dim)
        expected_bce = torch.nn.functional.binary_cross_entropy_with_logits(
            recon, x.view(-1, out_dim), reduction="sum"
        )
        assert torch.allclose(loss, expected_bce)

    def test_kl_term_grows_with_mu(self, featurised):
        out_dim = featurised["out_dim"]
        recon = torch.zeros(2, out_dim)
        x = torch.zeros(2, out_dim)
        zero = torch.zeros(2, 4)
        near = vae_loss(recon, x, zero, zero, out_dim)
        far = vae_loss(recon, x, torch.full((2, 4), 3.0), zero, out_dim)
        assert far > near


class TestVaeTrainStep:
    def _loader(self, featurised, batch_size=4):
        return torch.utils.data.DataLoader(
            featurised["data_list"], batch_size=batch_size
        )

    def test_returns_float(self, featurised):
        out_dim = featurised["out_dim"]
        vae = VAE(x_dim=out_dim, h_dim1=64, h_dim2=32, z_dim=8)
        opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
        loss = vae_train_step(
            vae, self._loader(featurised), opt, vae_loss,
            torch.device("cpu"), out_dim,
        )
        assert isinstance(loss, float) and np.isfinite(loss)

    def test_loss_decreases_over_epochs(self, featurised):
        """Several epochs on a tiny set should reduce reconstruction loss."""
        torch.manual_seed(0)
        out_dim = featurised["out_dim"]
        vae = VAE(x_dim=out_dim, h_dim1=64, h_dim2=32, z_dim=8)
        opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
        loader = self._loader(featurised)
        first = vae_train_step(vae, loader, opt, vae_loss, torch.device("cpu"), out_dim)
        for _ in range(15):
            last = vae_train_step(
                vae, loader, opt, vae_loss, torch.device("cpu"), out_dim
            )
        assert last < first

    def test_val_step_does_not_update_weights(self, featurised):
        out_dim = featurised["out_dim"]
        vae = VAE(x_dim=out_dim, h_dim1=64, h_dim2=32, z_dim=8)
        before = vae.fc1.weight.clone()
        vae_val_step(
            vae, self._loader(featurised), vae_loss, torch.device("cpu"), out_dim
        )
        assert torch.equal(vae.fc1.weight, before)


class TestVaeKfold:
    def test_kfold_runs(self, featurised):
        out_dim = featurised["out_dim"]
        torch.manual_seed(0)
        vae = VAE(x_dim=out_dim, h_dim1=32, h_dim2=16, z_dim=4)
        results = train_vae_kfold(
            vae, featurised["data_list"], out_dim=out_dim,
            epochs=2, n_splits=2, batch_size=4,
        )
        assert "fold_final_val_loss" in results
        assert len(results["fold_final_val_loss"]) == 2
        assert all(np.isfinite(v) for v in results["fold_final_val_loss"])

    def test_final_model_runs(self, featurised):
        out_dim = featurised["out_dim"]
        torch.manual_seed(0)
        vae = VAE(x_dim=out_dim, h_dim1=32, h_dim2=16, z_dim=4)
        train_vae_final_model(
            vae, featurised["data_list"], out_dim=out_dim, epochs=2, batch_size=4
        )


class TestVaeBundle:
    """Round-trip through the bundle API.

    VAE bundles are easy to load by hand (raw torch.load plus a separately
    read config) and thereby let weights and config drift apart. These pin down
    the VAEConfig branch of load_model_bundle that makes that unnecessary.
    """

    def test_roundtrip_restores_weights(self, featurised, tmp_path):
        out_dim = featurised["out_dim"]
        vae = VAE(x_dim=out_dim, h_dim1=32, h_dim2=16, z_dim=4)
        config = VAEConfig(x_dim=out_dim, h_dim1=32, h_dim2=16, z_dim=4)
        save_model_bundle(vae, str(tmp_path), "vae_bundle", config=config)

        loaded = load_model_bundle(str(tmp_path / "vae_bundle"))
        assert isinstance(loaded["config"], VAEConfig)
        assert isinstance(loaded["model"], VAE)
        for key, tensor in vae.state_dict().items():
            assert torch.equal(loaded["model"].state_dict()[key], tensor)

    def test_config_type_written(self, featurised, tmp_path):
        """config.json carries config_type=vae, which drives load dispatch."""
        import json

        out_dim = featurised["out_dim"]
        config = VAEConfig(x_dim=out_dim, h_dim1=32, h_dim2=16, z_dim=4)
        save_model_bundle(
            VAE(x_dim=out_dim, h_dim1=32, h_dim2=16, z_dim=4),
            str(tmp_path), "vae_bundle", config=config,
        )
        raw = json.loads((tmp_path / "vae_bundle" / "config.json").read_text())
        assert raw["config_type"] == "vae"

    def test_loaded_model_predicts_identically(self, featurised, tmp_path):
        """A restored VAE reconstructs identically to the original."""
        out_dim = featurised["out_dim"]
        torch.manual_seed(0)
        vae = VAE(x_dim=out_dim, h_dim1=32, h_dim2=16, z_dim=4)
        vae.eval()
        save_model_bundle(
            vae, str(tmp_path), "vae_bundle",
            config=VAEConfig(x_dim=out_dim, h_dim1=32, h_dim2=16, z_dim=4),
        )
        restored = load_model_bundle(str(tmp_path / "vae_bundle"))["model"]
        restored.eval()

        z = torch.randn(4, 4)
        with torch.no_grad():
            assert torch.allclose(vae.decoder(z), restored.decoder(z))

    def test_x_dim_must_be_positive(self):
        with pytest.raises(ValueError, match="x_dim must be positive"):
            VAEConfig(x_dim=0)

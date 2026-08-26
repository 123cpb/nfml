"""
Data loading and processing for experimental liquid crystal datasets.

Handles reading spreadsheet data, parsing SMILES strings, extracting
transition temperatures, and producing cleaned DataFrames ready for
featurisation.
"""
import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm

logger = logging.getLogger(__name__)


class Molecule:
    """Representation of a liquid crystal molecule with phase transition data.

    Parameters
    ----------
    smiles : str
        SMILES string for the molecule.
    transitions : str or None
        Raw transition temperature string (e.g. "K 50 SmA 80 N 120 I").
    """

    def __init__(self, smiles: str, transitions: Optional[str]) -> None:
        self.smiles = smiles
        self.transitions = transitions
        self.transitions_dict: dict = {}
        self.low_energy_conformer = None

    def gen_low_energy_conformer(
        self,
        num_conformers: int = 3,
        max_steps: int = 1000,
        threshold: float = 1e-4,
    ) -> Optional[Chem.Mol]:
        """Generate the lowest energy conformer using the MMFF94 force field.

        Parameters
        ----------
        num_conformers : int
            Number of conformers to generate.
        max_steps : int
            Maximum optimisation steps.
        threshold : float
            Energy convergence threshold.

        Returns
        -------
        rdkit.Chem.Mol or None
            Molecule with the lowest energy conformer, or None if failed.
        """
        raw_mol = Chem.MolFromSmiles(self.smiles)
        if raw_mol is None:
            logger.warning("Invalid SMILES string: %s", self.smiles)
            return None
        mol = Chem.AddHs(raw_mol)

        params = AllChem.ETKDGv3()
        conformer_ids = AllChem.EmbedMultipleConfs(
            mol, numConfs=num_conformers, params=params
        )

        if not conformer_ids:
            logger.warning("Conformer embedding failed for %s", self.smiles)
            return None

        energies = []
        for conf_id in conformer_ids:
            mmff_props = AllChem.MMFFGetMoleculeProperties(mol)
            if mmff_props is None:
                logger.warning("MMFF cannot be used for molecule: %s", self.smiles)
                return None

            try:
                ff = AllChem.MMFFGetMoleculeForceField(
                    mol, mmff_props, confId=conf_id
                )
                if ff is not None:
                    ff.Minimize(maxIts=max_steps, forceTol=threshold)
                    energy = ff.CalcEnergy()
                    energies.append((conf_id, energy))
            except Exception as e:
                logger.warning(
                    "MMFF optimisation error for %s: %s", self.smiles, e
                )
                return None

        if energies:
            energies.sort(key=lambda x: x[1])
            lowest_energy_conf_id = energies[0][0]

            mol_low_energy = Chem.Mol(mol)
            mol_low_energy.RemoveAllConformers()
            lowest_conf = mol.GetConformer(lowest_energy_conf_id)
            mol_low_energy.AddConformer(lowest_conf, assignId=True)
            mol_low_energy.SetIntProp("conf_id", 0)
            self.low_energy_conformer = mol_low_energy
            return mol_low_energy

        logger.warning("No valid conformers found for %s", self.smiles)
        return None

    def get_transition_temp(self, transition_of_interest: str) -> float:
        """Extract the transition temperature for a specific phase.

        Parameters
        ----------
        transition_of_interest : str
            Phase label to look up (e.g. "I", "N", "SmA"). Case-insensitive.

        Returns
        -------
        float
            Transition temperature in Kelvin, or ``np.nan`` if not found.
        """
        parsed_data = []

        phase_pattern = re.compile(r"[A-Za-z]+")
        temp_pattern = re.compile(r"[\d.]+")

        if self.transitions is not None:
            trans_str = str(self.transitions)
            phases = phase_pattern.findall(trans_str)
            temp_values = temp_pattern.findall(trans_str)

            temps_k = [np.round(float(temp) + 273.15, 1) for temp in temp_values]

            trans_dict: dict = {}

            # Handle the case where no temp after K
            if phases and phases[0] == "K":
                if not temps_k or not re.match(
                    r"[\d.]+", trans_str.split("K", 1)[1].strip()
                ):
                    trans_dict[phases[0]] = np.nan
                    phases = phases[1:]

            for i in range(len(phases)):
                if i < len(temps_k):
                    trans_dict[phases[i]] = temps_k[i]
                else:
                    trans_dict[phases[i]] = np.nan

            parsed_data.append(trans_dict)
        else:
            parsed_data.append({})

        final_temp = np.nan
        for trans_dict in parsed_data:
            for key in trans_dict:
                if key.lower() == transition_of_interest.lower():
                    final_temp = trans_dict[key]
                    break

        self.transitions_dict = parsed_data[0]
        return float(final_temp)


def process_exp_data(
    file_path: Path,
    prop_col: Optional[str] = None,
    transition: Optional[str] = None,
    deduplicate: bool = False,
) -> pd.DataFrame:
    """Process experimental data from a spreadsheet.

    Parameters
    ----------
    file_path : Path
        Path to the data file. ``.csv`` and ``.tsv`` are read as delimited
        text; anything else is read as a spreadsheet.
    prop_col : str, optional
        Column name for an additional molecular property.
    transition : str, optional
        Phase label to extract transition temperature for (e.g. "I").
    deduplicate : bool
        If True, remove rows with duplicate canonical SMILES (keeping first
        occurrence) before returning.

    Returns
    -------
    pd.DataFrame
        Processed DataFrame with columns: SMILES, LENGTH, TRANS_TEMP,
        RDKIT_MOL, PHASE_PRESENCE, PROP.
    """
    suffix = Path(file_path).suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_path)
    elif suffix == ".tsv":
        df = pd.read_csv(file_path, sep="\t")
    else:
        df = pd.read_excel(file_path)
    df = df.dropna(subset=["SMILES"])

    # create smiles, temps and props series
    smiles_series = df["SMILES"]

    if transition is not None:
        if "Transitions / dC" not in df.columns:
            raise ValueError(
                "Column 'Transitions / dC' not found in DataFrame. "
                f"Available columns: {list(df.columns)}"
            )
        temps_series = df["Transitions / dC"]
    else:
        temps_series = pd.Series([None] * len(smiles_series))

    if prop_col is not None:
        if prop_col not in df.columns:
            raise ValueError(
                f"Column '{prop_col}' not found in DataFrame. "
                f"Available columns: {list(df.columns)}"
            )
        prop_series = pd.to_numeric(df[prop_col], errors="coerce")
    else:
        prop_series = pd.Series([None] * len(smiles_series))

    smiles = []
    rdkit_molecules = []
    mol_sizes = []
    transition_temps = []
    props = []
    phase_presences = []

    # loop through serieses logging the failed molecules
    for smi, prop, temp in tqdm(
        zip(smiles_series, prop_series, temps_series), desc="Processing molecules"
    ):
        try:
            mol = Molecule(smi, temp)
            rdkit_mol = Chem.MolFromSmiles(mol.smiles)

            if transition is not None:
                transition_temp = mol.get_transition_temp(transition)
            else:
                transition_temp = np.nan

            if np.isnan(transition_temp):
                phase_presence = 0
            else:
                phase_presence = 1

            if rdkit_mol is not None:
                mol_size = len(rdkit_mol.GetAtoms())
            else:
                mol_size = 0

            transition_temps.append(transition_temp)
            rdkit_molecules.append(rdkit_mol)
            smiles.append(mol.smiles)
            mol_sizes.append(mol_size)
            phase_presences.append(phase_presence)
            props.append(prop)

        except Exception as e:
            logger.warning("Error processing molecule %s: %s", smi, e)

    logger.info(
        "Processed %d molecules with %d transition temps",
        len(smiles),
        len(transition_temps),
    )

    processed_df = pd.DataFrame(
        {
            "SMILES": smiles,
            "LENGTH": mol_sizes,
            "TRANS_TEMP": transition_temps,
            "RDKIT_MOL": rdkit_molecules,
            "PHASE_PRESENCE": phase_presences,
            "PROP": props,
        }
    )

    if deduplicate:
        canonical = []
        for smi in processed_df["SMILES"]:
            mol = Chem.MolFromSmiles(smi)
            canonical.append(Chem.MolToSmiles(mol) if mol is not None else None)
        processed_df["_canonical_smiles"] = canonical
        n_before = len(processed_df)
        processed_df = processed_df.drop_duplicates(
            subset="_canonical_smiles", keep="first"
        ).drop(columns="_canonical_smiles").reset_index(drop=True)
        logger.info(
            "Deduplication removed %d rows (%d -> %d)",
            n_before - len(processed_df),
            n_before,
            len(processed_df),
        )

    return processed_df

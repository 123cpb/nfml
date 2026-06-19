"""
Code used to analyse the datasets 
"""
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem 
import torch

from typing import List 

import os
from collections import Counter

import pandas as pd
import numpy as np
import torch

import os
from rdkit import Chem
from tqdm import tqdm



# SUBSTRUCTURE DISTRIBUTION

def count_mols(mol_dir="mols/"):
    """
    counting mols for ensembling

    args
    """
    mol_dbs = os.listdir(mol_dir)
    print(f"total mol databases {len(mol_dbs)}")

    mols = []
    for x in mol_dbs:
        df = pd.read_excel(mol_dir+x)
        smiles = df["SMILES"].to_list()
        mols.extend(smiles)

    counted_mols = Counter(mols)
    return counted_mols


def substructure_distribution(df, save_file="substructure_distribution.xlsx"):
    """
    calculate the substructure distribution of

    df: dataframe containing molecules to search through
    """

    smarts_mols = []
    functional_groups = []

    substructures_df = pd.read_excel("fg_frags.xlsx")
    results_list = []
    
    mols = [Chem.MolFromSmiles(x) for x in df["SMILES"].to_list()]
    nf_values = df["NF"].to_list()
    
    results = {}
    print(len(mols), len(nf_values))
    
    for i, (substructure, func_group) in enumerate(tqdm(zip(smarts_mols, functional_groups), total = len(smarts_mols), desc = "processing substructures")):
        nf_count = 0
        non_nf_count = 0
        total_matches = 0
    
        for j, (mol, nf_status) in enumerate(zip(mols, nf_values)):
            if mol is None:
                continue
            try:
                if mol.HasSubstructMatch(substructure):
                    total_matches += 1
                    if nf_status == 1.0:
                        nf_count += 1
                    elif nf_status == 0.0:
                        non_nf_count += 1
            except Exception as e:
                print(f"Error processing molecule {j} for substructure {func_group}: {str(e)}")
    
        percentage = 0 if total_matches == 0 else (nf_count / total_matches) * 100
    
        results[func_group] = {
            "non_nf_count": non_nf_count,
            "nf_count": nf_count,
            "total_matches": total_matches,
            "nf_percentage": round(percentage, 2),
            "match_percentage": round((total_matches / len(mols)) * 100, 2)
        }

        results_filtered = {k: v for k, v in results.items() if v["total_matches"] >=1}
        results_df = pd.DataFrame.from_dict(results_filtered, orient='index')
        return results_df


def plot_substructure_distribution(results_df, savefile="gen_dataset_substructures.svg"):
    """
    plot the distribution of the substructures found in a molecular dataset

    results_df: output of substructure
    """
    nf_v_nonnf = {
        r"$N_{F}$ ": results_df["nf_count"].to_list(),
        r"Non-$N_{F}$": results_df["non_nf_count"].to_list()
    }

    functional_groups = results_df.index.values.tolist()

    width = 0.5

    bottom = np.zeros(len(functional_groups))

    fig, ax = plt.subplots(figsize = (10, 6))

    for label, count in nf_v_nonnf.items():
        p = ax.bar(functional_groups, count, width, label=label, bottom = bottom)
        bottom += count
    ax.tick_params(axis='x', labelrotation=90)

    ax.legend(loc="upper right")
    plt.xlabel("Substructure")
    plt.title("Generated dataset substructure distribution")
    plt.ylabel("Average Substructure Presence Count")
    plt.tight_layout()
    plt.savefig(savefile, format="svg")


def plot_nf_percentage(results_df, savefile = "gen_nf_percentage.svg"):
    nf_percentage = results_df["nf_percentage"].tolist()
    functional_groups = results_df.index.values.tolist()

    width = 0.5


    fig, ax = plt.subplots(figsize =(10, 6))

    p = ax.bar(functional_groups, nf_percentage, width)

    ax.tick_params(axis='x', labelrotation=90)

    #ax.legend(loc="upper right")
    plt.xlabel("Substructure")
    plt.ylabel(r"$N_{F}$ percentage")
    plt.tight_layout()
    plt.savefig(savefile, format = 'svg')

def find_substructure_indices(graph, smarts_mol) -> List[tuple]:
    """
    graph: graph object of gen_df molecule
    smarts_mol: smarts mol object to search for

    return: list of tuples containing matches to atom indices
    """

    try:
        mol = Chem.MolFromSmiles(graph.smiles)
        if mol is None:
            raise ValueError(f"invalid smiles: {graph.smiles}")
        matches = mol.GetSubstructMatches(smarts_mol)
        return matches
    except Exception as e:
        print("no matches")
        return []

def mask_substructure(graph, atom_indices_to_mask):
    """
    graph: graph_data object
    atom_indices_to_mask: list of atom indices to mask in node matrix

    returns: masked graph
    """
    if not atom_indices_to_mask:
        return graph

    masked_graph = graph.clone()

    for idx in atom_indices_to_mask:
        # zero features
        masked_graph.x[idx] = torch.zeros_like(masked_graph.x[idx])

        edge_mask = torch.ones(masked_graph.edge_index.shape[1], dtype=torch.bool)
        for i, (src, dst) in enumerate(masked_graph.edge_index.t()):
            if (src.item() in atom_indices_to_mask) or (dst.item() in atom_indices_to_mask):
                edge_mask[i] = False
                
        if hasattr(masked_graph, 'edge_attr') and masked_graph.edge_attr is not None:
            masked_graph.edge_attr[~edge_mask] = torch.zeros_like(masked_graph.edge_attr[~edge_mask])

    return masked_graph


def predict(model, graph, device):
    """
    prediction of nf phase on graph
    """
    try:
        model.eval()
        graph = graph.to(device)
        out = model(graph.x, graph.edge_index, graph.batch)
        pred = out.round()
        return pred
    except Exception as e:
        print(f"prediction error: {e}")
        return None




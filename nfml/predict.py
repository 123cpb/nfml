"""
General prediction module for molecular property prediction.
Supports both single models and ensemble predictions for classification and regression tasks.
Can be used for any molecular property (e.g., NF, solubility, toxicity, etc.)
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import List, Dict, Union, Optional, Tuple, Any
from rdkit import Chem
from rdkit import RDLogger
from nfml.data import create_pytorch_geometric_graph_data_list_from_smiles
import warnings
import os
from datetime import datetime
from collections import Counter

from nfml import utils, data

RDLogger.DisableLog('rdApp.*')

def graph2mol(
    node_labels: np.ndarray,
    adjacency: np.ndarray,
    atom_decoder: Dict[int, int],
    bond_decoder: Dict[int, Any],
    strict: bool = True
) -> Optional[Chem.Mol]:
    """
    Convert graph representation to RDKit molecule.
    
    Args:
        node_labels: Atom types from latent space samples
        adjacency: Adjacency matrix representing bonds
        atom_decoder: Maps indices to atomic numbers
        bond_decoder: Maps indices to bond types
        strict: If True, sanitize the molecule
    
    Returns:
        RDKit Mol object or None if invalid
    """
    mol = Chem.RWMol()
    
    for node_label in node_labels:
        mol.AddAtom(Chem.Atom(atom_decoder[node_label]))
    
    for start, end in zip(*np.nonzero(adjacency)):
        if start < end:
            mol.AddBond(int(start), int(end), bond_decoder[adjacency[start, end]])
    
    if strict:
        try:
            Chem.SanitizeMol(mol)
        except:
            mol = None
    
    return mol

def sample_vae_latent_space(
    vae: nn.Module,
    n_samples: int,
    z_dim: int,
    max_size: int,
    atom_labels: List[int],
    row_dim: int,
    col_dim: int,
    atom_decoder: Dict[int, int],
    bond_decoder: Dict[int, Any],
    device: torch.device
) -> pd.DataFrame:
    """
    Sample molecules from VAE latent space.
    
    Args:
        vae: Trained VAE model
        n_samples: Number of samples to generate
        z_dim: Latent space dimension
        max_size: Maximum molecule size
        atom_labels: List of atom labels
        row_dim: Row dimension for reshaping
        col_dim: Column dimension for reshaping
        atom_decoder: Maps indices to atomic numbers
        bond_decoder: Maps indices to bond types
        device: Torch device
    
    Returns:
        DataFrame with generated SMILES
    """
    vae.to(device)
    vae.eval()
    
    with torch.no_grad():
        z = torch.randn(n_samples, z_dim).to(device)
        samples = vae.decoder(z)
    
    smiles_list = []
    
    for sample in samples.view(n_samples, 1, row_dim, col_dim).cpu():
        try:
            # Extract atom information
            atom_num = sample[0][:, 0:1].max(dim=0).indices[0].item() + 1
            if atom_num < max_size:
                sample = sample[0][:atom_num, :]
            else:
                sample = sample[0]
            
            # Process atoms
            atom_mat = sample[:, 1:len(atom_labels)+1]
            nodes_hard_max = torch.max(atom_mat, -1)[1]
            
            # Process bonds
            bond_mat = sample[:, len(atom_labels)+1:len(atom_labels)+1+5*atom_num]
            bond_mat = torch.tensor(np.array(bond_mat))
            bond_mats = []
            
            for i in range(0, bond_mat.shape[1], 5):
                B = np.zeros(shape=(atom_num, 5), dtype=np.int32)
                if i+6 > bond_mat.shape[1]:
                    bm = bond_mat[:, i:]
                else:
                    bm = bond_mat[:, i:i+5]
                    
                for n in range(bm.shape[0]):
                    b = bm[n]
                    B[n, torch.max(b, -1)[1]] = 1
                bond_mats.append(B)
            
            edges_hard = torch.tensor(bond_mats)
            edges_hard_max = torch.max(edges_hard, -1)[1]
            
            # Convert to molecule
            mol = graph2mol(
                nodes_hard_max.numpy(),
                edges_hard_max.numpy(),
                atom_decoder,
                bond_decoder,
                strict=True
            )
            
            if mol and '.' not in Chem.MolToSmiles(mol):
                smiles_list.append(Chem.MolToSmiles(mol))
                
        except Exception as e:
            continue
    
    return pd.DataFrame({'SMILES': smiles_list})

def predict_single_model(
    model: nn.Module,
    smiles_list: List[str],
    device: torch.device,
    task_type: str = "classification",
    scaler: Optional[Any] = None,
    batch_size: int = 32
) -> np.ndarray:
    """
    Make predictions using a single model.
    
    Args:
        model: Trained PyTorch model
        smiles_list: List of SMILES strings
        device: Torch device
        task_type: "classification" or "regression"
        scaler: Scaler for regression tasks
        batch_size: Batch size for prediction
    
    Returns:
        Array of predictions
    """
    model.to(device)
    model.eval()
    
    # Create graphs
    graphs = create_pytorch_geometric_graph_data_list_from_smiles(smiles_list)
    for graph in graphs:
        graph.x = graph.x.float()
    
    predictions = []
    
    with torch.no_grad():
        for graph in graphs:
            graph = graph.to(device)
            
            output = model(graph.x, graph.edge_index, graph.batch)
            
            if task_type == "classification":
                pred = output.round().cpu().numpy()
            else:  # regression
                pred = output.cpu().numpy()
                if scaler is not None:
                    pred = scaler.inverse_transform(pred.reshape(-1, 1))
            
            predictions.append(pred.flatten())
    
    return np.vstack(predictions)

def predict_ensemble(
    models: List[Union[nn.Module, Dict[str, Any]]],
    smiles_list: List[str],
    device: torch.device,
    task_type: str = "classification",
    scaler: Optional[Any] = None,
    aggregation: str = "mean",
    return_all: bool = False
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Make predictions using an ensemble of models.
    
    Args:
        models: List of models or list of dicts with 'model' key
        smiles_list: List of SMILES strings
        device: Torch device
        task_type: "classification" or "regression"
        scaler: Scaler for regression tasks
        aggregation: How to aggregate predictions ("mean", "median", "vote")
        return_all: If True, return all predictions along with aggregated
    
    Returns:
        Aggregated predictions (and optionally all predictions)
    """
    all_predictions = []
    
    for model_item in models:
        # Handle both model objects and dict format
        if isinstance(model_item, dict):
            model = model_item['model']
        else:
            model = model_item
        
        preds = predict_single_model(
            model, smiles_list, device, task_type, scaler
        )
        all_predictions.append(preds)
    
    all_predictions = np.array(all_predictions)
    
    # Aggregate predictions
    if task_type == "classification":
        if aggregation == "vote":
            # Majority voting for classification
            aggregated = np.round(np.mean(all_predictions, axis=0))
        else:
            # Mean probability then threshold
            aggregated = np.round(np.mean(all_predictions, axis=0))
    else:  # regression
        if aggregation == "mean":
            aggregated = np.mean(all_predictions, axis=0)
        elif aggregation == "median":
            aggregated = np.median(all_predictions, axis=0)
        else:
            raise ValueError(f"Unknown aggregation method: {aggregation}")
    
    if return_all:
        return aggregated, all_predictions
    return aggregated

def predict_molecular_properties(
    models: Union[nn.Module, List[nn.Module], List[Dict]],
    df: pd.DataFrame,
    property_name: str,
    task_type: str = "classification",
    device: torch.device = torch.device("cpu"),
    scaler: Optional[Any] = None,
    filter_value: Optional[float] = None,
    ensemble_aggregation: str = "mean",
    return_uncertainty: bool = False
) -> pd.DataFrame:
    """
    General function for molecular property prediction.
    
    Args:
        models: Single model, list of models, or list of model dicts
        df: DataFrame with SMILES column
        property_name: Name for the predicted property column
        task_type: "classification" or "regression"
        device: Torch device
        scaler: Scaler for regression tasks
        filter_value: If provided, filter predictions to this value (classification only)
        ensemble_aggregation: Method for ensemble aggregation
        return_uncertainty: If True, add uncertainty columns for ensembles
    
    Returns:
        DataFrame with predictions
    """
    smiles_list = df["SMILES"].tolist()
    
    # Handle single model vs ensemble
    if isinstance(models, (list, tuple)):
        if return_uncertainty:
            predictions, all_preds = predict_ensemble(
                models, smiles_list, device, task_type, scaler,
                ensemble_aggregation, return_all=True
            )
            uncertainty = np.std(all_preds, axis=0)
        else:
            predictions = predict_ensemble(
                models, smiles_list, device, task_type, scaler,
                ensemble_aggregation
            )
    else:
        predictions = predict_single_model(
            models, smiles_list, device, task_type, scaler
        )
    
    # Create result DataFrame
    result_df = pd.DataFrame({
        "SMILES": smiles_list,
        property_name: predictions.flatten()
    })
    
    if return_uncertainty and isinstance(models, (list, tuple)):
        result_df[f"{property_name}_std"] = uncertainty.flatten()
    
    # Apply filtering if requested (classification only)
    if filter_value is not None and task_type == "classification":
        result_df = result_df[result_df[property_name] == filter_value]
    
    # Sort by property value for regression
    if task_type == "regression":
        result_df = result_df.sort_values(by=property_name)
    
    return result_df

def batch_predict_with_multiple_models(
    df: pd.DataFrame,
    model_configs: List[Dict],
    device: torch.device = torch.device("cpu"),
    save_dir: Optional[str] = None,
    prefix: Optional[str] = None
) -> Dict[str, pd.DataFrame]:
    """
    Run predictions with multiple model configurations.
    
    Args:
        df: Input DataFrame with SMILES
        model_configs: List of model configuration dictionaries containing:
            - 'models': Single model or list of models
            - 'property_name': Name of the property being predicted
            - 'task_type': 'classification' or 'regression'
            - 'scaler': Optional scaler for the models
            - 'name': Optional name for the model set
        device: Torch device
        save_dir: Directory to save results
        prefix: Prefix for saved files
    
    Returns:
        Dictionary of results
    """
    results = {}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    for config in model_configs:
        models = config['models']
        property_name = config['property_name']
        task_type = config['task_type']
        scaler = config.get('scaler', None)
        model_name = config.get('name', f"{property_name}_{task_type}")
        
        print(f"Processing {task_type} for {property_name}: {model_name}")
        
        pred_df = predict_molecular_properties(
            models=models,
            df=df,
            property_name=property_name,
            task_type=task_type,
            device=device,
            scaler=scaler
        )
        
        results[model_name] = pred_df
        
        if save_dir:
            filename = f"{prefix}_{model_name}_{timestamp}.pkl" if prefix else f"{model_name}_{timestamp}.pkl"
            filepath = os.path.join(save_dir, filename)
            pred_df.to_pickle(filepath)
            print(f"  Saved to {filepath}")
    
    return results

def ensemble_voting_prediction(
    models: List[Union[nn.Module, Dict]],
    df: pd.DataFrame,
    property_name: str,
    min_votes_required: int,
    device: torch.device,
    positive_value: float = 1.0,
    filter_smarts: Optional[str] = None,
    save_intermediate: bool = True,
    save_dir: Optional[str] = None
) -> pd.DataFrame:
    """
    General ensemble voting for classification predictions.
    
    Args:
        models: List of classifier models or model dictionaries
        df: Input DataFrame with SMILES
        property_name: Name of the property being predicted
        min_votes_required: Minimum number of positive predictions needed
        device: Torch device
        positive_value: Value considered as positive prediction (default 1.0)
        filter_smarts: Optional SMARTS pattern to filter molecules
        save_intermediate: Whether to save intermediate results
        save_dir: Directory for saving results
    
    Returns:
        DataFrame with molecules that passed the voting threshold
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if save_dir is None:
        save_dir = f"predictions_{property_name}_{timestamp}"
    
    if save_intermediate:
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(f"{save_dir}/intermediate", exist_ok=True)
    
    # Store predictions from each model
    all_predictions = {}
    positive_predictions = []
    
    for i, model_item in enumerate(models):
        if isinstance(model_item, dict):
            model = model_item['model']
            model_name = model_item.get('name', f'model_{i}')
        else:
            model = model_item
            model_name = f'model_{i}'
        
        print(f"Processing classifier: {model_name}")
        
        # Get predictions
        pred_df = predict_molecular_properties(
            models=model,
            df=df,
            property_name=property_name,
            task_type="classification",
            device=device
        )
        
        # Apply SMARTS filter if provided
        if filter_smarts:
            pred_df = utils.filter_by_smarts(pred_df, filter_smarts)
        
        # Remove dummy atoms
        pred_df = utils.remove_dummy_atoms(pred_df)
        
        # Save intermediate results
        if save_intermediate:
            pred_path = f"{save_dir}/intermediate/pred_{model_name}_{timestamp}.pkl"
            pred_df.to_pickle(pred_path)
            
            # Save positive predictions
            positive_df = pred_df[pred_df[property_name] == positive_value]
            if len(positive_df) > 0:
                excel_path = f"{save_dir}/{model_name}_{len(positive_df)}_molecules.xlsx"
                positive_df.to_excel(excel_path)
        
        # Store predictions
        all_predictions[model_name] = pred_df
        
        # Track positive predictions
        positive_smiles = pred_df[pred_df[property_name] == positive_value]["SMILES"].tolist()
        positive_predictions.extend(positive_smiles)
    
    # Count votes for each molecule
    vote_counts = Counter(positive_predictions)
    
    # Filter molecules by minimum vote requirement
    consensus_molecules = {
        smiles: count for smiles, count in vote_counts.items() 
        if count >= min_votes_required
    }
    
    unique_smiles = list(dict.fromkeys(df["SMILES"]))  # preserve input order
    zero_vote_smiles = [s for s in unique_smiles if s not in vote_counts]
    

    print(f"\nVoting Results for {property_name}:")
    print(f"  Total unique molecules: {len(set(df['SMILES']))}")
    print(f"  Molecules with any positive prediction: {len(vote_counts)}")
    print(f"  Molecules with >= {min_votes_required} votes: {len(consensus_molecules)}")
    
    # Build result entries: include consensus molecules (>= min_votes) and zero-vote molecules
    entries = list(consensus_molecules.items()) + [(s, 0) for s in zero_vote_smiles]
    
    result_df = pd.DataFrame(entries, columns=["SMILES", "vote_count"])
    result_df = result_df.sort_values("vote_count", ascending=False)
    
    return result_df


def predict_properties_for_consensus(
    consensus_df: pd.DataFrame,
    property_configs: List[Dict],
    device: torch.device,
    save_results: bool = True,
    output_filename: Optional[str] = None
) -> pd.DataFrame:
    """
    General function to predict multiple properties for consensus molecules.
    
    Args:
        consensus_df: DataFrame with molecules that passed voting
        property_configs: List of property configuration dictionaries containing:
            - 'models': List of models for ensemble prediction
            - 'property_name': Name of the property
            - 'task_type': 'regression' or 'classification'
            - 'scaler': Optional scaler for the models
            - 'unit_conversion': Optional dict with 'factor' and 'offset' for unit conversion
            - 'add_uncertainty': Whether to include uncertainty estimates
        device: Torch device
        save_results: Whether to save final results
        output_filename: Custom output filename
    
    Returns:
        DataFrame with all predictions
    """
    result_df = consensus_df.copy()
    
    for config in property_configs:
        models = config['models']
        property_name = config['property_name']
        task_type = config.get('task_type', 'regression')
        scaler = config.get('scaler', None)
        add_uncertainty = config.get('add_uncertainty', True)
        
        print(f"\nPredicting {property_name} with {len(models)} models...")
        
        pred_df = predict_molecular_properties(
            models=models,
            df=result_df,
            property_name=property_name,
            task_type=task_type,
            device=device,
            scaler=scaler,
            ensemble_aggregation="mean",
            return_uncertainty=add_uncertainty
        )
        
        # Apply unit conversion if specified
        if 'unit_conversion' in config:
            conversion = config['unit_conversion']
            factor = conversion.get('factor', 1)
            offset = conversion.get('offset', 0)
            new_col_name = conversion.get('new_name', f"{property_name}_converted")
            
            pred_df[new_col_name] = pred_df[property_name] * factor + offset
            if add_uncertainty and f"{property_name}_std" in pred_df.columns:
                pred_df[f"{new_col_name}_std"] = pred_df[f"{property_name}_std"] * abs(factor)
        
        # Merge predictions with result
        for col in pred_df.columns:
            if col != "SMILES":
                result_df[col] = pred_df[col]
    
    if save_results:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if output_filename is None:
            output_filename = f"final_predictions_{timestamp}.xlsx"
        result_df.to_excel(f"data/{output_filename}", index=False)
        print(f"\nSaved final predictions to data/{output_filename}")
    
    return result_df

def predict_transition_temperature_for_smiles(
    smiles: str,
    models: list,
    scaler: Optional[Any],
    device: torch.device,
    property_name: str = "TRANSITION_TEMP",
    ensemble_aggregation: str = "mean"
) -> float:
    """
    Predict the mean transition temperature for a single SMILES string using an ensemble of models.

    Args:
        smiles: SMILES string of the molecule.
        models: List of trained models (or model dicts).
        scaler: Scaler used for regression (can be None).
        device: Torch device.
        property_name: Name for the property (default: "TRANSITION_TEMP").
        ensemble_aggregation: Aggregation method ("mean" or "median").

    Returns:
        Mean predicted transition temperature (float).
    """
    import pandas as pd

    # Create a DataFrame with the single SMILES
    df = pd.DataFrame({"SMILES": [smiles]})

    # Use predict_molecular_properties to get predictions
    pred_df = predict_molecular_properties(
        models=models,
        df=df,
        property_name=property_name,
        task_type="regression",
        device=device,
        scaler=scaler,
        ensemble_aggregation=ensemble_aggregation,
        return_uncertainty=False
    )

    # Return the mean prediction
    return float(pred_df[property_name].iloc[0])


def predict_nf_classification(
    nf_classifier_models: List[Dict],
    df: pd.DataFrame,
    min_votes_required: int,
    device: torch.device,
    filter_smarts: Optional[str] = None
) -> pd.DataFrame:
    """
    NF-specific wrapper for ensemble voting prediction.
    
    Args:
        nf_classifier_models: List of NF classifier models
        df: Input DataFrame with SMILES
        min_votes_required: Minimum number of positive predictions needed
        device: Torch device
        filter_smarts: Optional SMARTS pattern to filter molecules
    
    Returns:
        DataFrame with NF-positive molecules that passed voting
    """
    return ensemble_voting_prediction(
        models=nf_classifier_models,
        df=df,
        property_name="NF",
        min_votes_required=min_votes_required,
        device=device,
        positive_value=1.0,
        filter_smarts=filter_smarts,
        save_intermediate=True,
        save_dir="nf_predictions"
    )

def predict_nf_temperatures(
    consensus_df: pd.DataFrame,
    nf_temp_models: List[Dict],
    mp_temp_models: Optional[List[Dict]] = None,
    nf_temp_scaler: Optional[Any] = None,
    mp_temp_scaler: Optional[Any] = None,
    device: torch.device = torch.device("cpu"),
    save_results: bool = True
) -> pd.DataFrame:
    """
    NF-specific wrapper for temperature prediction.
    
    Args:
        consensus_df: DataFrame with NF-positive molecules
        nf_temp_models: List of NF temperature models
        mp_temp_models: Optional list of melting point temperature models
        nf_temp_scaler: Scaler for NF temperature
        mp_temp_scaler: Scaler for melting point temperature
        device: Torch device
        save_results: Whether to save results
    
    Returns:
        DataFrame with temperature predictions
    """
    property_configs = []
    
    # NF temperature configuration
    if nf_temp_models:
        property_configs.append({
            'models': nf_temp_models,
            'property_name': 'NF_TEMP_K',
            'task_type': 'regression',
            'scaler': nf_temp_scaler,
            'unit_conversion': {
                'factor': 1,
                'offset': -273.15,
                'new_name': 'NF_TEMP_C'
            },
            'add_uncertainty': True
        })
    
    # MP temperature configuration
    if mp_temp_models:
        property_configs.append({
            'models': mp_temp_models,
            'property_name': 'MP_TEMP_K',
            'task_type': 'regression',
            'scaler': mp_temp_scaler,
            'unit_conversion': {
                'factor': 1,
                'offset': -273.15,
                'new_name': 'MP_TEMP_C'
            },
            'add_uncertainty': True
        })
    
    result_df = predict_properties_for_consensus(
        consensus_df=consensus_df,
        property_configs=property_configs,
        device=device,
        save_results=save_results,
        output_filename="nf_temperature_predictions.xlsx"
    )
    
    # Sort by NF temperature if available
    if "NF_TEMP_C" in result_df.columns:
        result_df = result_df.sort_values("NF_TEMP_C")
    
    return result_df

def filter_predictions(
    df: pd.DataFrame,
    filters: Dict[str, Any]
) -> pd.DataFrame:
    """
    Apply filters to prediction DataFrame.
    
    Args:
        df: DataFrame with predictions
        filters: Dictionary of column names and filter criteria
    
    Returns:
        Filtered DataFrame
    """
    result = df.copy()
    
    for column, criterion in filters.items():
        if column not in result.columns:
            continue
        
        if isinstance(criterion, (list, tuple)):
            # Range filter
            if len(criterion) == 2:
                result = result[(result[column] >= criterion[0]) & 
                               (result[column] <= criterion[1])]
        else:
            # Exact match
            result = result[result[column] == criterion]
    
    return result

def combine_predictions(
    dfs: List[pd.DataFrame],
    on: str = "SMILES",
    how: str = "inner"
) -> pd.DataFrame:
    """
    Combine multiple prediction DataFrames.
    
    Args:
        dfs: List of DataFrames to combine
        on: Column to join on
        how: Join method
    
    Returns:
        Combined DataFrame
    """
    if not dfs:
        return pd.DataFrame()
    
    result = dfs[0]
    for df in dfs[1:]:
        result = pd.merge(result, df, on=on, how=how)
    
    return result

if __name__ == '__main__':
    # Example usage for NF prediction
    pass
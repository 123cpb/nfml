"""
Calculate average attribution statistics for molecular substructures across multiple models
"""

import pandas as pd
import numpy as np
import torch
from pathlib import Path
import os
from rdkit import Chem
from tqdm import tqdm
import pickle

# Import necessary functions from your modules
from nfml import data, models, analysis
from nfml.utils import load_classifiers

def make_predictions(models_list, mol_df, device='cpu'):
    """
    make predictions on molecules using loaded models
    
    args:
        models_list: List of model dictionaries
        mol_df: DataFrame containing SMILES to predict
        device: torch device
        
    returns:
        updated models_list with prediction data attached
    """
    for model_dict in tqdm(models_list, desc="Making predictions"):
        model = model_dict['model']
        model_name = model_dict['name']
        
        print(f"\nMaking predictions with {model_name}")
        
        # create graph data from SMILES 
        smiles_list = mol_df['SMILES'].tolist()
        graphs = data.create_pytorch_geometric_graph_data_list_from_smiles(smiles_list)
        
        print(f"Created {len(graphs)} valid graphs from {len(smiles_list)} SMILES")
        
        # make predictions
        pred_list = []
        for graph in tqdm(graphs, desc="Predicting", leave=False):
            if graph is None:
                pred_list.append(None)
                continue
            
            pred = analysis.predict(model, graph, device)
            if pred is not None:
                pred_list.append(pred.item())
            else:
                pred_list.append(None)
        
        # create prediction dataframe with only valid molecules
        valid_smiles = [g.smiles for g in graphs]
        
        pred_df = pd.DataFrame({
            'SMILES': valid_smiles,
            'PRED': pred_list,
            'NF': [1.0 if p is not None and p >= 0.5 else 0.0 for p in pred_list]
        })
        
        # attach predictions directly to model dictionary
        model_dict['pred_df'] = {
            'prediction_data': pred_df
        }
        
        # save predictions
        save_dir = Path("predictions")
        save_dir.mkdir(exist_ok=True)
        pred_df.to_pickle(save_dir / f"pred_data_{model_name}.pkl")
        print(f"Saved predictions to predictions/pred_data_{model_name}.pkl")
    
    return models_list
    
def load_substructures(fg_file="data/fg_frags.xlsx"):
    """
    Load functional group SMARTS patterns from Excel file
    
    args:
        fg_file: path to excel file containing functional groups
        
    returns:
        dictionary mapping functional group names to SMARTS patterns
    """
    df = pd.read_excel(fg_file)
    smarts_dict = {}
    
    for _, row in df.iterrows():
        fg_name = row['functional_group']
        smarts_str = row['SMARTS']
        
        try:
            smarts_mol = Chem.MolFromSmarts(smarts_str)
            if smarts_mol is not None:
                smarts_dict[fg_name] = smarts_mol
            else:
                print(f"Warning: Could not parse SMARTS for {fg_name}: {smarts_str}")
        except Exception as e:
            print(f"Error processing {fg_name}: {str(e)}")
    
    print(f"Loaded {len(smarts_dict)} functional groups")
    return smarts_dict

def validate_and_clean_predictions(models_list):
    """
    remove invalid SMILES from prediction dataframes to prevent errors
    
    args:
        models_list: List of model dictionaries with predictions
        
    returns:
        updated models_list with cleaned prediction data
    """

    
    for model_dict in models_list:
        if 'pred_df' not in model_dict:
            continue
            
        pred_df = model_dict['pred_df']['prediction_data']
        original_len = len(pred_df)
        
        # Filter out rows with invalid SMILES (safety check)
        valid_mask = []
        for smiles in pred_df['SMILES']:
            mol = Chem.MolFromSmiles(smiles)
            valid_mask.append(mol is not None)
        
        pred_df_clean = pred_df[valid_mask].reset_index(drop=True)
        
        # Update the model dictionary
        model_dict['pred_df']['prediction_data'] = pred_df_clean
        
        removed = original_len - len(pred_df_clean)
        if removed > 0:
            print(f"  {model_dict['name']}: Removed {removed} invalid SMILES ({len(pred_df_clean)} remaining)")
        else:
            print(f"  {model_dict['name']}: All {len(pred_df_clean)} molecules valid")
    
    return models_list


def calculate_attribution(model, pred_df, functional_group, device, metrics="positive"):
    """
    calculate an attribution metric for a substructure
    
    args:
        model: loaded model
        pred_df: DataFrame containing SMILES and predictions
        functional_group: smarts pattern calculating attribution metric for
        device: torch device
        metrics: "positive" or "negative"
        
    returns:
        dict: Dictionary containing attribution statistics
    """
    attribution = []
    
    # Configure for positive or negative metrics
    if metrics == "positive":
        attri_val = 1.0
        # Filter for NF molecules
        filtered_df = pred_df[pred_df['NF'] == 1.0]
    elif metrics == "negative":
        attri_val = 0.0
        # Filter for non-NF molecules
        filtered_df = pred_df[pred_df['NF'] == 0.0]
    else:
        raise ValueError(f"Unsupported metrics value: {metrics}. Must be 'positive' or 'negative'")
    
    # analysis_stats
    stats = {
        "total_molecules": len(pred_df), 
        "graphs_with_substructure": 0,
        f"{'nf' if metrics == 'positive' else 'non_nf'}_molecules_with_substructure": 0,
    }
    
    stats[f"{'nf' if metrics == 'positive' else 'non_nf'}_molecules"] = len(filtered_df)
    
    # Create all graphs at once from filtered molecules
    smiles_list = filtered_df["SMILES"].tolist()
    graphs = data.create_pytorch_geometric_graph_data_list_from_smiles(smiles_list)
    
    # Process each graph
    for i, graph in enumerate(tqdm(graphs, desc=f"Processing {'NF' if metrics == 'positive' else 'non-NF'} molecules")):
        try:
            if graph is None:
                continue
                
            matches = analysis.find_substructure_indices(graph, functional_group)
            
            # If an empty list is returned move on 
            if not matches:
                continue
                
            stats['graphs_with_substructure'] += 1
            stats[f"{'nf' if metrics == 'positive' else 'non_nf'}_molecules_with_substructure"] += 1
            
            atom_indices = [list(match) for match in matches]
            masked_graph = analysis.mask_substructure(graph, atom_indices)
            masked_prediction = analysis.predict(model, masked_graph, device)
            
            if masked_prediction is not None:
                # positive attribution: NF phase disappears when masked (1 - 0 gives a positive metric)
                # negative attribution: non-NF phase appears when masked (0 - 1 gives a negative metric) 
                attribution.append(attri_val - masked_prediction.item())
        except Exception as e:
            print(f"Error processing graph {i}: {e}")
            continue
            
    if attribution:
        calc_metric = sum(attribution) / len(attribution)
    else:
        calc_metric = None
    
    stats["metric"] = calc_metric
    
    return stats


def calculate_attribution_stats(models_list, smarts_dict, device, metrics=["positive"], save_file="save.pkl"):
    """
    Calculate attribution statistics for multiple models and substructures
    
    Args:
        models_list (list): List of model dictionaries
        smarts_dict (dict): Dictionary of substructure names to SMARTS patterns
        device: PyTorch device
        metrics (list): List of metrics to calculate, options: "positive", "negative"
        save_file (str): File to save results
        
    Returns:
        dict: Dictionary containing attribution statistics for each model and substructure
    """
    models_stats = {}
    
    # Pre-compute all graphs for each model once
    for model_dict in tqdm(models_list, desc="Processing models"):
        model = model_dict["model"]
        pred_df = model_dict["pred_df"]["prediction_data"]
        model_name = model_dict['name']
        
        models_stats[model_name] = {}
        
        for metric in metrics:
            print(f"Calculating {metric} attribution metrics for model {model_name}")
            substructure_analysis = {}
            
            for substructure_name, functional_group in tqdm(smarts_dict.items(), desc=f"Processing substructures ({metric})"):
                print(f"Analyzing {substructure_name}")
                stats = calculate_attribution(model, pred_df, functional_group, device, metric)
                substructure_analysis[substructure_name] = stats
               
            models_stats[model_name][f"{metric}_attribution"] = substructure_analysis
        
        # Save intermediate results
        with open(save_file, 'wb') as f:
            pickle.dump(models_stats, f)
            
    return models_stats


def calculate_average_attribution_metrics(attribution_stats):
    """
    Calculate average attribution metrics across all models
    
    Args:
        attribution_stats: Dictionary from calculate_attribution_stats
        
    Returns:
        DataFrame with average metrics for each substructure
    """
    # Collect metrics for each substructure across models
    substructure_metrics = {}
    
    for model_name, model_data in attribution_stats.items():
        for metric_type in ['positive_attribution', 'negative_attribution']:
            if metric_type not in model_data:
                continue
            
            for substructure, stats in model_data[metric_type].items():
                if substructure not in substructure_metrics:
                    substructure_metrics[substructure] = {
                        'positive_metrics': [],
                        'negative_metrics': [],
                        'positive_sample_counts': [],
                        'negative_sample_counts': [],
                        'total_molecules': []
                    }
                
                metric_value = stats.get('metric')
                if metric_value is not None:
                    if metric_type == 'positive_attribution':
                        substructure_metrics[substructure]['positive_metrics'].append(metric_value)
                        substructure_metrics[substructure]['positive_sample_counts'].append(
                            stats.get('nf_molecules_with_substructure', 0)
                        )
                    else:
                        substructure_metrics[substructure]['negative_metrics'].append(metric_value)
                        substructure_metrics[substructure]['negative_sample_counts'].append(
                            stats.get('non_nf_molecules_with_substructure', 0)
                        )
                    
                    substructure_metrics[substructure]['total_molecules'].append(
                        stats.get('total_molecules', 0)
                    )
    
    # Calculate averages
    results = []
    for substructure, metrics in substructure_metrics.items():
        result = {
            'substructure': substructure,
            'avg_positive_attribution': np.mean(metrics['positive_metrics']) if metrics['positive_metrics'] else None,
            'std_positive_attribution': np.std(metrics['positive_metrics']) if metrics['positive_metrics'] else None,
            'n_models_positive': len(metrics['positive_metrics']),
            'avg_positive_sample_count': np.mean(metrics['positive_sample_counts']) if metrics['positive_sample_counts'] else 0,
            'avg_negative_attribution': np.mean(metrics['negative_metrics']) if metrics['negative_metrics'] else None,
            'std_negative_attribution': np.std(metrics['negative_metrics']) if metrics['negative_metrics'] else None,
            'n_models_negative': len(metrics['negative_metrics']),
            'avg_negative_sample_count': np.mean(metrics['negative_sample_counts']) if metrics['negative_sample_counts'] else 0,
        }
        results.append(result)
    
    # Create DataFrame and sort by average positive attribution
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('avg_positive_attribution', ascending=False)
    
    return results_df

def main():
    """
    Main function to run the complete attribution analysis pipeline
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # load molecular database
    mol_db_path = "data/example_gen_db.xlsx"
    mol_df = pd.read_excel(mol_db_path)
    print(f"Loaded {len(mol_df)} molecules from {mol_db_path}")
    
    #  load models
    models_dir = "models/classifiers"
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.pth')]
    print(f"Found {len(model_files)} model files")
    
    loaded_models = load_classifiers(
        model_filenames=model_files,
        target_dir=models_dir,
        x_dim=79,
        device=device
    )
    
    if not loaded_models:
        print("Error: No models were successfully loaded!")
        return
    
    # 3. Make predictions and attach to model dictionaries
    print("\n=== Making Predictions ===")
    loaded_models = make_predictions(loaded_models, mol_df, device=device)
    
    # 4. Validate and clean prediction data
    loaded_models = validate_and_clean_predictions(loaded_models)
    
    # 5. Load functional groups
    print("\n=== Loading Functional Groups ===")
    smarts_dict = load_substructures("data/fg_frags.xlsx")
    
    # 6. Calculate attribution statistics
    print("\n=== Calculating Attribution Statistics ===")
    attribution_stats = calculate_attribution_stats(
        models_list=loaded_models,
        smarts_dict=smarts_dict,
        device=device,
        metrics=["positive"],
        save_file="data/nf_paper_positive_attribution_stats.pkl"
    )
    
    # 6. Calculate average metrics
    print("\n=== Calculating Average Attribution Metrics ===")
    avg_metrics_df = calculate_average_attribution_metrics(attribution_stats)
    
    # 8. Save results
    output_path = "data/positive_average_attribution_metrics.xlsx"
    avg_metrics_df.to_excel(output_path, index=False)
    print(f"\nSaved average attribution metrics to {output_path}")
    
    # Display summary
    print("\n=== Summary Statistics ===")
    print(f"Total substructures analyzed: {len(avg_metrics_df)}")
    print(f"Substructures with positive attribution: {avg_metrics_df['avg_positive_attribution'].notna().sum()}")
    print(f"Substructures with negative attribution: {avg_metrics_df['avg_negative_attribution'].notna().sum()}")
    
    print("\nTop 5 substructures by positive attribution:")
    print(avg_metrics_df[['substructure', 'avg_positive_attribution', 'std_positive_attribution', 
                          'n_models_positive']].head())
    
    print("\nTop 5 substructures by negative attribution:")
    top_negative = avg_metrics_df.sort_values('avg_negative_attribution', ascending=False)
    print(top_negative[['substructure', 'avg_negative_attribution', 'std_negative_attribution',
                        'n_models_negative']].head())
    
    return avg_metrics_df, attribution_stats

if __name__ == "__main__":
    # Create necessary directories
    os.makedirs("data", exist_ok=True)
    os.makedirs("predictions", exist_ok=True)
    
    # Run main analysis
    avg_metrics_df, attribution_stats = main()
    
    print("\n=== Analysis Complete ===")
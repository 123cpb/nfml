"""
Run this script to generate molecules 
"""

import sys

from nfml import predict, models, utils, data

import torch
import warnings
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# generate dateframe of generated molecules
   
def generate_molecules(model, source_df, max_length, file_name: str, loops: int, 
                      z_dim, samples, device, atom_labels, row_dim, col_dim, 
                      atom_decoder, bond_decoder):
    """
    Generate molecules using a VAE model and save results to Excel file.
    
    Args:
        model: The trained VAE model
        source_df: Source dataframe containing reference data
        max_length: Maximum length for generated molecules
        file_name: Name of the output file (without extension)
        loops: Number of generation iterations
        z_dim: Dimensionality of the latent space
        samples: Number of samples to generate per iteration
        device: Device to run the model on (cpu/cuda)
        atom_labels: Labels for atoms used in the model
        row_dim: Row dimension for the model
        col_dim: Column dimension for the model
        atom_decoder: Decoder for atoms
        bond_decoder: Decoder for bonds
    
    Returns:
        pd.DataFrame: Final dataframe containing all generated molecules
    """
    import torch
    import pandas as pd
    
    # Define full path
    path = "data/" + file_name + ".xlsx"
    
    # Create blank Excel file if it doesn't exist
    if torch.cuda.is_available():
        model.to(device)
    
    try:
        all_df = pd.read_excel(path)
    except FileNotFoundError:
        all_df = pd.DataFrame({"SMILES": []})  # Create completely blank DataFrame
        all_df.to_excel(path, index=False)
    
    for i in range(loops):  # Loop specified number of times
        print(f"Iteration {i + 1}: all_df shape = {all_df.shape}")
        
        # Generate predictions
        vae_df = predict.sample_vae_latent_space(
            vae=model,
            n_samples=samples,
            z_dim=z_dim,
            max_size=max_length,
            atom_labels=atom_labels,
            row_dim=row_dim,
            col_dim=col_dim,
            atom_decoder=atom_decoder,
            bond_decoder=bond_decoder,
            device=device
        )
        
        # Save generated molecules
        gen_df = utils.save_generated_mols(vae_df, source_df=source_df, 
                                         file_name=f"generated_molecules_last_batch.xlsx")
        print(f"Iteration {i + 1}: gen_df shape = {gen_df.shape}")
        
        # Add to molecular database
        all_df = utils.add_to_mol_db(gen_df, file_name + ".xlsx")
        print(f"Iteration {i + 1}: Updated all_df shape = {all_df.shape}")
    
    return all_df


if __name__ == "__main__":
     
    MAX_LENGTH=120

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)

    # DATA PROCESSING
    df = data.process_exp_data("data/nf_list.xlsx", transition="I")

    # create atom and bond encoder/decoders from mol objects
    rdkit_mols = df["RDKIT_MOLS"].tolist()
    atom_encoder, atom_decoder, bond_encoder, bond_decoder = data.coders(rdkit_mols)
    vae_train_loader, vae_test_loader, data_list, row_dim, col_dim, out_dim, atom_labels = data.vae_dataloaders(df=df, bond_encoder=bond_encoder, split=0.8, max_length=MAX_LENGTH, batch_size=32)

    model_name = "NF_VAE_lr_0.001_hdim1_1024_hdim2_256_zdim_128_bs_32_e_10_s_5.pth"

    vae = models.VAE(x_dim=out_dim, h_dim1=1024, h_dim2=256, z_dim=128)
    utils.load_params(model=vae, target_dir="models/NF_VAE", model_name=model_name)

    warnings.filterwarnings(action='ignore')
        
    all_df = generate_molecules(
            models=vae,
            source_df=df,
            file_name="nf_db",
            max_length=MAX_LENGTH,
            loops=100,
            z_dim=128,
            samples=10000,
            device=device
        )
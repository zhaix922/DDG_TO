import torch
import pytorch_lightning as pl
import time
import torch.nn.functional as F
import pickle
import os
import hydra
from omegaconf import DictConfig
from datasets import dataset
from diffusion_model import DDG_TO
from metrics.molecular_metrics_train import TrainMolecularMetricsDiscrete
from metrics.molecular_metrics_sampling import SamplingMolecularMetrics
from metrics.train_loss import TrainLossDiscrete
from metrics.abstract_metrics import SumExceptBatchMetric, SumExceptBatchKL, NLL
from analysis.visualization import MolecularVisualization
from diffusion.noise_schedule import PredefinedNoiseScheduleDiscrete, MarginalTransition

import utils
from diffusion import diffusion_utils
from pytorch_lightning import Trainer

from copy import deepcopy
from OOD.fgw_input_utils import (
    build_fgw_input_from_graphlist,
    build_fgw_input_from_loader
)
from OOD.FGW import parallelized_get_features

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
torch.set_float32_matmul_precision("medium")

from itertools import chain
import random

def load_dataset_infos(cfg):
    
    datamodule = dataset.DataModule(cfg)
    datamodule.prepare_data()
    dataset_infos = dataset.DataInfos(datamodule=datamodule, cfg=cfg)
    train_smiles, reference_smiles = datamodule.get_train_smiles()
    dataset_infos.compute_input_output_dims(datamodule=datamodule)
    train_metrics = TrainMolecularMetricsDiscrete(dataset_infos)
    sampling_metrics = SamplingMolecularMetrics(
        dataset_infos, train_smiles, reference_smiles
    )
    visualization_tools = MolecularVisualization(dataset_infos)
    model_kwargs = {
        "dataset_infos": dataset_infos,
        "train_metrics": train_metrics,
        "sampling_metrics": sampling_metrics,
        "visualization_tools": visualization_tools,
    }
    return model_kwargs


def get_resume(cfg, model_kwargs):
    """Resumes a run. It loads previous config without allowing to update keys (used for testing)."""
    saved_cfg = cfg.copy()
    name = cfg.general.name + "_resume"
    resume = cfg.general.test_only
    batch_size = cfg.train.batch_size
    model = DDG_TO.load_from_checkpoint(resume, **model_kwargs)
    cfg = model.cfg
    cfg.general.test_only = resume
    cfg.general.name = name
    cfg.train.batch_size = batch_size
    cfg = utils.update_config_with_new_keys(cfg, saved_cfg)
    return cfg, model


def get_resume_adaptive(cfg, model_kwargs):
    """Resumes a run. It loads previous config but allows to make some changes (used for resuming training)."""
    saved_cfg = cfg.copy()
    # Fetch path to this file to get base path
    current_path = os.path.dirname(os.path.realpath(__file__))
    root_dir = current_path.split("outputs")[0]

    resume_path = os.path.join(root_dir, cfg.general.resume)

    if cfg.model.type == "discrete":
        model = DDG_TO.load_from_checkpoint(
            resume_path, **model_kwargs
        )
    else:
        raise NotImplementedError("Unknown model")

    new_cfg = model.cfg
    for category in cfg:
        for arg in cfg[category]:
            new_cfg[category][arg] = cfg[category][arg]

    new_cfg.general.resume = resume_path
    new_cfg.general.name = new_cfg.general.name + "_resume"

    new_cfg = utils.update_config_with_new_keys(new_cfg, saved_cfg)
    return new_cfg, model


def create_generator_pair(model, perturb_std=0.01):
    """
    generator ID and generator OOD
    """
    # guidence generator（ID）
    generator = model.eval()
    # generator（perso_OOD）
    generator_ood = deepcopy(generator).eval()
    with torch.no_grad():
        for param in generator_ood.parameters():
            noise = torch.randn_like(param) * perturb_std
            param.add_(noise)

    return generator, generator_ood


def filter_generated_graphs_by_fgw(generated_graphs_id, generated_graphs_ood, reference_loader, alpha=0.5, threshold=None, ref_sample_size=1500):
    """
    Bilateral filtering: using the training set as the ID reference and the OOD-generator–produced graphs as the OOD reference.
    """
    print(f"Debug: generated_graphs_id type: {type(generated_graphs_id)}, length: {len(generated_graphs_id)}")
    if len(generated_graphs_id) > 0:
        print(f"Debug: first element type: {type(generated_graphs_id[0])}")
        if isinstance(generated_graphs_id[0], (list, tuple)):
            print(f"Debug: first element length: {len(generated_graphs_id[0])}")
    
    list_C_id, list_F_id, list_h_id = build_fgw_input_from_graphlist(generated_graphs_id)
    list_C_ood, list_F_ood, list_h_ood = build_fgw_input_from_graphlist(generated_graphs_ood)
    list_C_ref, list_F_ref, list_h_ref = build_fgw_input_from_loader(reference_loader)
    
    if len(list_C_ref) > ref_sample_size:
        indices = random.sample(range(len(list_C_ref)), ref_sample_size)
        list_C_ref = [list_C_ref[i] for i in indices]
        list_F_ref = [list_F_ref[i] for i in indices]
        list_h_ref = [list_h_ref[i] for i in indices]
    
    Katoms_ref = len(list_C_ref)
    Katoms_ood = len(list_C_ood)
    
    print(f"Computing SSG scores for {len(generated_graphs_id)} ID graphs and {len(generated_graphs_ood)} OOD graphs...")
    print(f"Debug: list_C_id length: {len(list_C_id)}, list_C_ood length: {len(list_C_ood)}")
    
    if not isinstance(alpha, torch.Tensor):
        alpha = torch.tensor(alpha, dtype=torch.float64, device='cpu')
    
    print("Computing ID graphs vs Reference (training data)...")
    fgw_id_vs_ref = parallelized_get_features(
        Katoms_ref, list_C_id, list_F_id, list_h_id,
        list_C_ref, list_F_ref, list_h_ref, alpha=alpha
    )
    
    print("Computing ID graphs vs OOD graphs...")
    fgw_id_vs_ood = parallelized_get_features(
        Katoms_ood, list_C_id, list_F_id, list_h_id,
        list_C_ood, list_F_ood, list_h_ood, alpha=alpha
    )
    
    print("Computing OOD graphs vs Reference (training data)...")
    fgw_ood_vs_ref = parallelized_get_features(
        Katoms_ref, list_C_ood, list_F_ood, list_h_ood,
        list_C_ref, list_F_ref, list_h_ref, alpha=alpha
    )
    
    id_vs_ref_scores = fgw_id_vs_ref.mean(dim=1)  
    id_vs_ood_scores = fgw_id_vs_ood.mean(dim=1)  
    
    prototype_score = id_vs_ref_scores - id_vs_ood_scores  
    ood_vs_ref_scores = fgw_ood_vs_ref.mean(dim=1) 
    
    ood_score = ood_vs_ref_scores  
    if threshold is None:
        topk = 100
        
        actual_topk_id = min(topk, len(generated_graphs_id))
        actual_topk_ood = min(topk, len(generated_graphs_ood))
        
        print(f"Debug: Selecting top {actual_topk_id} ID graphs from {len(generated_graphs_id)} available")
        print(f"Debug: Selecting top {actual_topk_ood} OOD graphs from {len(generated_graphs_ood)} available")
        
        if actual_topk_id > 0:
            selected_idx_id = torch.topk(-prototype_score, actual_topk_id).indices
        else:
            selected_idx_id = torch.tensor([], dtype=torch.long)
            
        if actual_topk_ood > 0:
            selected_idx_ood = torch.topk(ood_score, actual_topk_ood).indices
        else:
            selected_idx_ood = torch.tensor([], dtype=torch.long)
    else:
        
        selected_idx_id = (prototype_score < threshold).nonzero().squeeze()
        selected_idx_ood = (ood_score > threshold).nonzero().squeeze()
    
    selected_graphs_id = [generated_graphs_id[i] for i in selected_idx_id]
    selected_graphs_ood = [generated_graphs_ood[i] for i in selected_idx_ood]
    
    print(f"Selected {len(selected_graphs_id)} prototype graphs and {len(selected_graphs_ood)} OOD graphs")
    return selected_graphs_id, selected_graphs_ood, prototype_score, ood_score


def flatten_graphs(batched_graphs):
    
    print(f"Debug: flatten_graphs input type: {type(batched_graphs)}, length: {len(batched_graphs)}")
    if len(batched_graphs) > 0:
        print(f"Debug: first element type: {type(batched_graphs[0])}")
        if isinstance(batched_graphs[0], (list, tuple)):
            print(f"Debug: first element length: {len(batched_graphs[0])}")
    
    if len(batched_graphs) > 0 and isinstance(batched_graphs[0], (list, tuple)) and len(batched_graphs[0]) == 2:
        if isinstance(batched_graphs[0][0], torch.Tensor) and isinstance(batched_graphs[0][1], torch.Tensor):
            print("Debug: Input appears to be already flattened [atom_types, edge_types] format")
            return batched_graphs, True  
    
    flattened = list(chain.from_iterable(batched_graphs))
    print(f"Debug: flattened length: {len(flattened)}")
    return flattened, False  

def regroup_graphs(flat_graphs, batch_size, was_flattened=False):
    print(f"Debug: regroup_graphs input type: {type(flat_graphs)}, length: {len(flat_graphs)}, was_flattened: {was_flattened}")
    if len(flat_graphs) > 0:
        print(f"Debug: first element type: {type(flat_graphs[0])}")
        if isinstance(flat_graphs[0], (list, tuple)):
            print(f"Debug: first element length: {len(flat_graphs[0])}")
    
    if not was_flattened:
        print("Debug: Data was not flattened, returning as is")
        return flat_graphs
    
    grouped = [flat_graphs[i:i + batch_size] for i in range(0, len(flat_graphs), batch_size)]
    print(f"Debug: grouped into {len(grouped)} batches")
    return grouped

@hydra.main(
    version_base="1.1", config_path="../configs", config_name="config"
)
def main(cfg: DictConfig):
    datamodule = dataset.DataModule(cfg)
    datamodule.prepare_data()
    dataset_infos = dataset.DataInfos(datamodule=datamodule, cfg=cfg)
    train_smiles, reference_smiles = datamodule.get_train_smiles()

    dataset_infos.compute_input_output_dims(datamodule=datamodule)
    train_metrics = TrainMolecularMetricsDiscrete(dataset_infos)

    sampling_metrics = SamplingMolecularMetrics(
        dataset_infos, train_smiles, reference_smiles
    )
    visualization_tools = MolecularVisualization(dataset_infos)

    model_kwargs = {
        "dataset_infos": dataset_infos,
        "train_metrics": train_metrics,
        "sampling_metrics": sampling_metrics,
        "visualization_tools": visualization_tools,
    }

    if cfg.general.test_only:
        # When testing, previous configuration is fully loaded
        cfg, _ = get_resume(cfg, model_kwargs)
        os.chdir(cfg.general.test_only.split("checkpoints")[0])
    elif cfg.general.resume is not None:
        # When resuming, we can override some parts of previous configuration
        cfg, _ = get_resume_adaptive(cfg, model_kwargs)
        os.chdir(cfg.general.resume.split("checkpoints")[0])

    model = DDG_TO(cfg=cfg, **model_kwargs)
    trainer = Trainer(
        gradient_clip_val=cfg.train.clip_grad,
        accelerator="gpu"
        if torch.cuda.is_available() and cfg.general.gpus > 0
        else "cpu",
        devices=cfg.general.gpus
        if torch.cuda.is_available() and cfg.general.gpus > 0
        else None,
        max_epochs=cfg.train.n_epochs,
        enable_checkpointing=False,
        check_val_every_n_epoch=cfg.train.check_val_every_n_epoch,
        val_check_interval=cfg.train.val_check_interval,
        strategy="ddp" if cfg.general.gpus > 1 else "auto",
        enable_progress_bar=cfg.general.enable_progress_bar,
        callbacks=[],
        reload_dataloaders_every_n_epochs=0,
        logger=[],
    )

    #  Generator and  OOD Generator
    generator, generator_ood = create_generator_pair(model, perturb_std=0.01) 
    
    print("Sampling from ID generator...")
    start_time_id = time.time()
    generated_graphs_id = generator.sample_batch(batch_id=0,
        batch_size=cfg.general.samples_to_generate,
        y= torch.zeros((cfg.general.samples_to_generate, model.ydim_output), device=model.device),
        keep_chain=0,
        number_chain_steps=cfg.general.number_chain_steps,
        save_final=cfg.general.samples_to_save)
    end_time_id = time.time()
    print("Sampling from OOD generator...")
    start_time_ood = time.time()
    generated_graphs_ood = generator_ood.sample_batch(batch_id=0,
        batch_size=cfg.general.samples_to_generate,
        y= torch.zeros((cfg.general.samples_to_generate, model.ydim_output), device=model.device),
        keep_chain=0,
        number_chain_steps=cfg.general.number_chain_steps,
        save_final=cfg.general.samples_to_save)
    end_time_ood = time.time()
    
    flat_graphs_ood, was_flattened_ood = flatten_graphs(generated_graphs_ood)
    flat_graphs_id, was_flattened_id = flatten_graphs(generated_graphs_id)
    
    print("Filtering graphs with bilateral SSG...")
    start_time_fgw = time.time()
    selected_graphs_id, selected_graphs_ood, prototype_score, ood_score = filter_generated_graphs_by_fgw(
        flat_graphs_id, flat_graphs_ood, datamodule.train_dataloader()
    )
    end_time_fgw = time.time()
    
    selected_graphs_ood = regroup_graphs(selected_graphs_ood, cfg.general.samples_to_generate, was_flattened_ood)
    selected_graphs_id = regroup_graphs(selected_graphs_id, cfg.general.samples_to_generate, was_flattened_id)
    
    if hasattr(cfg, 'training') and hasattr(cfg.training, 'prototype_graphs_path') and cfg.training.prototype_graphs_path:
        prototype_path = cfg.training.prototype_graphs_path
    else:
        prototype_path = "template_outputs/prototype_graphs.pt"
    
    if hasattr(cfg, 'training') and hasattr(cfg.training, 'ood_graphs_path') and cfg.training.ood_graphs_path:
        ood_path = cfg.training.ood_graphs_path
    else:
        ood_path = "template_outputs/ood_graphs.pt"
    
    os.makedirs(os.path.dirname(prototype_path), exist_ok=True)
    os.makedirs(os.path.dirname(ood_path), exist_ok=True)
    
    torch.save(selected_graphs_id, prototype_path)
    torch.save(selected_graphs_ood, ood_path)
    print(f"Template graphs saved to {prototype_path} and {ood_path}")
    
    id_duration = end_time_id - start_time_id
    ood_duration = end_time_ood - start_time_ood
    fgw_time = end_time_fgw - start_time_fgw

    with open("generate_template.log", "a") as f:
        f.write(f"[ID Sampling] Time taken: {id_duration:.2f} seconds\n")
        f.write(f"[OOD Sampling] Time taken: {ood_duration:.2f} seconds\n")
        f.write(f"[Bilateral SSG Filtering] Time taken: {fgw_time:.2f} seconds\n")
        f.write(f"[Prototype Score Range] Min: {prototype_score.min():.4f}, Max: {prototype_score.max():.4f}\n")
        f.write(f"[OOD Score Range] Min: {ood_score.min():.4f}, Max: {ood_score.max():.4f}\n")
        f.write("="*40 + "\n")

if __name__ == "__main__":
    main()
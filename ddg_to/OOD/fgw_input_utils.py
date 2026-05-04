import torch
from torch_geometric.data import Data
from diffusion.distributions import DistributionNodes
import utils as utils
from datasets.dataset import *
from datasets.abstract_dataset import *


def pyg_to_fgw_features(data):
    
    num_nodes = data.x.size(0)
    device = data.x.device  

    
    if data.x.dim() == 1:
        F = torch.nn.functional.one_hot(data.x, num_classes=118).float()
    else:
        F = data.x.float()

    
    C = torch.ones((num_nodes, num_nodes), dtype=torch.float64, device=device) * 1e6
    C.fill_diagonal_(0)
    for i in range(data.edge_index.size(1)):
        u = data.edge_index[0, i].item()
        v = data.edge_index[1, i].item()
        C[u, v] = 1.0

    
    h = torch.ones(num_nodes, dtype=torch.float64, device=device) / num_nodes

    return C, F, h

def build_fgw_input_from_loader(dataloader):
    
    list_C, list_F, list_h = [], [], []
    for data in dataloader:
        data_list = data.to_data_list()  
        for graph in data_list:
            C, F, h = pyg_to_fgw_features(graph)
            list_C.append(C)
            list_F.append(F)
            list_h.append(h)
    return list_C, list_F, list_h

def build_fgw_input_from_graphlist(graph_list):
    
    list_C, list_F, list_h = [], [], []
    
    
    flattened_graphs = []
    for item in graph_list:
        if isinstance(item, (list, tuple)):
            
            if len(item) > 0 and isinstance(item[0], (list, tuple)) and len(item[0]) == 2:
                
                flattened_graphs.extend(item)
            else:
                
                flattened_graphs.append(item)
        else:
            flattened_graphs.append(item)
    
    for g in flattened_graphs:
        try:
            
            if isinstance(g, (list, tuple)) and len(g) == 2:
                atom_types, edge_types = g
                if isinstance(atom_types, torch.Tensor) and isinstance(edge_types, torch.Tensor):
                    C, F, h = sample_result_to_fgw_features(atom_types, edge_types)
                else:
                    print(f"Skip invalid: atom_types={type(atom_types)}, edge_types={type(edge_types)}")
                    continue
            elif hasattr(g, 'x') and hasattr(g, 'edge_index'):
                
                C, F, h = pyg_to_fgw_features(g)
            else:
                print(f"Skip unrecognized graph format: {type(g)}")
                continue
                
            list_C.append(C)
            list_F.append(F)
            list_h.append(h)
        except Exception as e:
            print(f"Error processing graph: {e}, graph type: {type(g)}")
            continue
    
    
    return list_C, list_F, list_h

def sample_result_to_fgw_features(atom_types, edge_types):
    
    num_nodes = atom_types.size(0)
    device = atom_types.device  
    
    
    F = torch.nn.functional.one_hot(atom_types, num_classes=118).float()
    
    
    C = torch.ones((num_nodes, num_nodes), dtype=torch.float64, device=device) * 1e6
    C.fill_diagonal_(0)
    
    
    edge_adj = (edge_types > 0).float()  
    
    
    C = torch.where(edge_adj > 0, torch.tensor(1.0, dtype=torch.float64, device=device), C)
    
    
    h = torch.ones(num_nodes, dtype=torch.float64, device=device) / num_nodes
    
    return C, F, h

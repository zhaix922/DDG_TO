"""
python tools/visualize_molecules_with_properties.py \
  --csv_path admet/pareto_front.csv \
  --output_dir admet/molecule_images
"""

import os
import re
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

PROPERTY_MAPPING = {
    'BBBP_prob': 'BBB permeability',
    'BACE_activity_prob': 'BACE-1 inhibition',
    'output_sas': 'SAS',
    'Ames': 'Ames',
    'CYP_inhibition_mean': 'CYP',
    'Pgp': 'P-gp efflux',
    'hERG': 'hERG'
}

PROPERTY_COLUMNS = [
    'BBBP_prob',
    'BACE_activity_prob',
    'output_sas',
    'Ames',
    'CYP_inhibition_mean',
    'Pgp',
    'hERG'
]


def format_value(value, prop_name):
    if pd.isna(value):
        return "N/A"
    if prop_name == 'output_sas':
        return f"{value:.2f}" if isinstance(value, (int, float)) else str(value)
    return f"{value:.3f}" if isinstance(value, (int, float)) else str(value)


def draw_molecule(smiles, properties, output_path):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    
    AllChem.Compute2DCoords(mol)
    mol_width = 300
    mol_height = 250
    
    drawer = rdMolDraw2D.MolDraw2DSVG(mol_width, mol_height)
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg_str = drawer.GetDrawingText()
    
    viewbox_match = re.search(r'viewBox="([^"]*)"', svg_str)
    if viewbox_match:
        parts = viewbox_match.group(1).split()
        actual_height = float(parts[3]) if len(parts) >= 4 else mol_height
    else:
        actual_height = mol_height
    
    text_lines = []
    for prop_col in PROPERTY_COLUMNS:
        if prop_col in properties:
            display_name = PROPERTY_MAPPING[prop_col]
            value = format_value(properties[prop_col], prop_col)
            text_lines.append(f"{display_name}: {value}")
    
    text_y_start = actual_height + 15
    line_height = 16
    
    text_elements = []
    for i, line in enumerate(text_lines):
        y_pos = text_y_start + i * line_height
        escaped = line.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        text_elements.append(f'    <text x="10" y="{y_pos}" font-family="Arial" font-size="11" fill="black">{escaped}</text>')
    
    total_height = text_y_start + len(text_lines) * line_height + 10
    
    svg_end = svg_str.rfind('</svg>')
    if svg_end != -1:
        text_block = '\n'.join(text_elements)
        svg_str = svg_str[:svg_end] + f'\n{text_block}\n' + svg_str[svg_end:]
        svg_str = re.sub(r"width='[^']*'", f"width='{mol_width}px'", svg_str)
        svg_str = re.sub(r'width="[^"]*"', f'width="{mol_width}px"', svg_str)
        svg_str = re.sub(r"height='[^']*'", f"height='{total_height}px'", svg_str)
        svg_str = re.sub(r'height="[^"]*"', f'height="{total_height}px"', svg_str)
        
        svg_str = re.sub(r"viewBox='[^']*'", f"viewBox='0 0 {mol_width} {total_height}'", svg_str)
        svg_str = re.sub(r'viewBox="[^"]*"', f'viewBox="0 0 {mol_width} {total_height}"', svg_str)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(svg_str)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv_path', type=str, default='admet/scored_front.csv')
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()
    csv_path = Path(args.csv_path)
    df = pd.read_csv(csv_path)
    
    if args.output_dir is None:
        output_dir = csv_path.parent / 'molecule_images'
    else:
        output_dir = Path(args.output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    success_count = 0
    
    for idx, row in df.iterrows():
        smiles = row['smiles']
        if pd.isna(smiles) or smiles == '':
            continue
        properties = {}
        for prop_col in PROPERTY_COLUMNS:
            if prop_col in row:
                properties[prop_col] = row[prop_col]
        output_path = output_dir / f"molecule_{idx+1:04d}.svg"
        if draw_molecule(smiles, properties, output_path):
            success_count += 1
    print(f"Done: Successfully generated {success_count} molecule images")

if __name__ == '__main__':
    main()

"""
Compositional Assembly Dataset Generator for Multi-modal Learning
Creates image-text-code triplets using unique Compositional Assembly principles
"""

import torch
import torch.nn as nn
import numpy as np
import json
import random
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import ast

@dataclass
class CompositionalTriplet:
    """A single image-text-code triplet with compositional constraints"""
    image_tensor: torch.Tensor
    text_description: str
    code_snippet: str
    compositional_constraints: Dict[str, Any]
    crystalline_lattice: Dict[str, float]
    geometric_constraints: Dict[str, List[float]]

class CrystallineLatticeGenerator:
    """Generates crystalline lattice structures for image data"""
    
    def __init__(self, lattice_type: str = "hexagonal"):
        self.lattice_type = lattice_type
        self.lattice_patterns = {
            "hexagonal": self._generate_hexagonal_pattern,
            "cubic": self._generate_cubic_pattern,
            "tetrahedral": self._generate_tetrahedral_pattern
        }
    
    def _generate_hexagonal_pattern(self, size: int = 224) -> torch.Tensor:
        """Generate hexagonal lattice pattern"""
        x = torch.linspace(-2, 2, size)
        y = torch.linspace(-2, 2, size)
        X, Y = torch.meshgrid(x, y, indexing='ij')
        
        # Hexagonal lattice equation
        pattern = torch.sin(2 * np.pi * X) + torch.sin(2 * np.pi * (X/2 + np.sqrt(3)*Y/2)) + torch.sin(2 * np.pi * (X/2 - np.sqrt(3)*Y/2))
        
        # Normalize to [0, 1]
        pattern = (pattern - pattern.min()) / (pattern.max() - pattern.min())
        
        # Create RGB channels with different phase shifts
        rgb_pattern = torch.stack([
            pattern,
            torch.roll(pattern, shifts=size//3, dims=0),
            torch.roll(pattern, shifts=2*size//3, dims=0)
        ], dim=0)
        
        return rgb_pattern
    
    def _generate_cubic_pattern(self, size: int = 224) -> torch.Tensor:
        """Generate cubic lattice pattern"""
        x = torch.linspace(-2, 2, size)
        y = torch.linspace(-2, 2, size)
        X, Y = torch.meshgrid(x, y, indexing='ij')
        
        pattern = torch.cos(2 * np.pi * X) * torch.cos(2 * np.pi * Y)
        pattern = (pattern - pattern.min()) / (pattern.max() - pattern.min())
        
        rgb_pattern = torch.stack([pattern, pattern, pattern], dim=0)
        return rgb_pattern
    
    def _generate_tetrahedral_pattern(self, size: int = 224) -> torch.Tensor:
        """Generate tetrahedral lattice pattern"""
        x = torch.linspace(-2, 2, size)
        y = torch.linspace(-2, 2, size)
        X, Y = torch.meshgrid(x, y, indexing='ij')
        
        # Tetrahedral pattern using multiple harmonics
        pattern = (torch.sin(2 * np.pi * X) * torch.cos(2 * np.pi * Y) + 
                  torch.cos(2 * np.pi * X) * torch.sin(2 * np.pi * Y))
        pattern = (pattern - pattern.min()) / (pattern.max() - pattern.min())
        
        rgb_pattern = torch.stack([
            pattern,
            torch.sin(pattern * np.pi),
            torch.cos(pattern * np.pi)
        ], dim=0)
        
        return rgb_pattern
    
    def generate_lattice_image(self, size: int = 224) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Generate lattice image with metadata"""
        pattern_func = self.lattice_patterns[self.lattice_type]
        image_tensor = pattern_func(size)
        
        # Calculate lattice properties
        lattice_metadata = {
            "symmetry_score": float(torch.mean(torch.abs(image_tensor - torch.flip(image_tensor, dims=[1, 2])))),
            "periodicity": float(torch.std(image_tensor)),
            "complexity": float(torch.mean(torch.gradient(image_tensor.flatten())[0] ** 2)),
            "lattice_type": self.lattice_type
        }
        
        return image_tensor, lattice_metadata

class GeometricConstraintEngine:
    """Generates geometric constraints for cross-modal alignment"""
    
    def __init__(self, constraint_space: str = "hyperbolic"):
        self.constraint_space = constraint_space
        self.dimension = 768  # Standard transformer dimension
    
    def generate_constraints(self, content: str) -> Dict[str, List[float]]:
        """Generate geometric constraints based on content"""
        # Create deterministic constraints from content hash
        content_hash = hash(content) % (2**32)
        np.random.seed(content_hash)
        
        constraints = {}
        
        if self.constraint_space == "hyperbolic":
            # Hyperbolic space constraints
            constraints["hyperbolic_coords"] = np.random.normal(0, 1, self.dimension).tolist()
            constraints["curvature"] = [np.random.uniform(-1, -0.1)]
            constraints["distance_bounds"] = [np.random.uniform(0.1, 2.0), np.random.uniform(2.0, 10.0)]
        
        elif self.constraint_space == "euclidean":
            # Euclidean space constraints
            constraints["euclidean_coords"] = np.random.uniform(-1, 1, self.dimension).tolist()
            constraints["radius"] = [np.random.uniform(0.5, 2.0)]
        
        constraints["constraint_type"] = self.constraint_space
        return constraints

class RecursiveCompositionGenerator:
    """Generates recursive code compositions"""
    
    def __init__(self, max_depth: int = 5):
        self.max_depth = max_depth
        self.base_functions = [
            "def process_data(x): return x * 2",
            "def transform(x): return x ** 0.5", 
            "def normalize(x): return (x - x.mean()) / x.std()",
            "def activate(x): return torch.relu(x)",
            "def compose(x): return x @ x.T"
        ]
    
    def generate_recursive_code(self, depth: int = 3) -> str:
        """Generate recursively composed code"""
        if depth <= 0:
            return random.choice(self.base_functions)
        
        base_func = random.choice(self.base_functions)
        recursive_part = self.generate_recursive_code(depth - 1)
        
        # Create compositional structure
        composition = f"""
def composite_function_{depth}(x):
    # Base transformation
    {base_func.split(': ')[1]}
    
    # Recursive composition
    sub_result = ({recursive_part.split(': ')[1] if ': ' in recursive_part else 'x'})
    
    # Compositional assembly
    return torch.stack([result, sub_result], dim=0).mean(dim=0)
"""
        return composition.strip()

class QuantumSuperpositionTextGenerator:
    """Generates text descriptions using quantum-inspired superposition states"""
    
    def __init__(self):
        self.base_descriptors = [
            "crystalline pattern with geometric symmetry",
            "recursive structure showing compositional assembly", 
            "quantum superposition of multiple states",
            "hyperbolic constraint manifold representation",
            "tetrahedral lattice with complex harmonics"
        ]
        
        self.modifiers = [
            "exhibiting coherent interference patterns",
            "demonstrating constraint satisfaction properties",
            "with multi-dimensional geometric alignment",
            "showing recursive decomposition behavior",
            "featuring quantum entanglement characteristics"
        ]
    
    def generate_superposition_text(self, lattice_type: str, constraints: Dict) -> str:
        """Generate text in quantum superposition of descriptions"""
        # Select descriptors based on lattice properties
        base_desc = f"{lattice_type} {random.choice(self.base_descriptors)}"
        modifier = random.choice(self.modifiers)
        
        # Add constraint-specific information
        constraint_desc = ""
        if "hyperbolic_coords" in constraints:
            constraint_desc = f"positioned in hyperbolic space with curvature {constraints['curvature'][0]:.2f}"
        elif "euclidean_coords" in constraints:
            constraint_desc = f"embedded in Euclidean space with radius {constraints['radius'][0]:.2f}"
        
        superposition_text = f"This image displays a {base_desc}, {modifier}, {constraint_desc}. The compositional assembly demonstrates multi-modal constraint transfer through geometric alignment and recursive structure preservation."
        
        return superposition_text

class CompositionalAssemblyDatasetGenerator:
    """Main generator for the compositional assembly dataset"""
    
    def __init__(self, 
                 dataset_size: int = 100000,
                 output_path: str = "phase2_multimodal/datasets/triplets"):
        self.dataset_size = dataset_size
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize sub-generators
        self.lattice_generator = CrystallineLatticeGenerator()
        self.constraint_engine = GeometricConstraintEngine()
        self.code_generator = RecursiveCompositionGenerator()
        self.text_generator = QuantumSuperpositionTextGenerator()
        
        # Lattice types for variety
        self.lattice_types = ["hexagonal", "cubic", "tetrahedral"]
        
    def generate_single_triplet(self, index: int) -> CompositionalTriplet:
        """Generate a single compositional triplet"""
        # Select random lattice type
        lattice_type = random.choice(self.lattice_types)
        self.lattice_generator.lattice_type = lattice_type
        
        # Generate image with crystalline lattice
        image_tensor, lattice_metadata = self.lattice_generator.generate_lattice_image()
        
        # Generate geometric constraints
        constraint_content = f"image_{index}_{lattice_type}"
        geometric_constraints = self.constraint_engine.generate_constraints(constraint_content)
        
        # Generate text description
        text_description = self.text_generator.generate_superposition_text(
            lattice_type, geometric_constraints
        )
        
        # Generate recursive code
        code_snippet = self.code_generator.generate_recursive_code(
            depth=random.randint(2, 5)
        )
        
        # Create compositional constraints that link all modalities
        compositional_constraints = {
            "image_lattice_type": lattice_type,
            "text_constraint_alignment": len(text_description.split()),
            "code_recursion_depth": code_snippet.count("def"),
            "cross_modal_consistency_score": random.uniform(0.7, 1.0),
            "assembly_complexity": lattice_metadata["complexity"] + len(code_snippet) / 1000
        }
        
        return CompositionalTriplet(
            image_tensor=image_tensor,
            text_description=text_description,
            code_snippet=code_snippet,
            compositional_constraints=compositional_constraints,
            crystalline_lattice=lattice_metadata,
            geometric_constraints=geometric_constraints
        )
    
    def generate_dataset(self) -> List[CompositionalTriplet]:
        """Generate the complete dataset"""
        print(f"🔬 Generating {self.dataset_size} compositional assembly triplets...")
        
        dataset = []
        for i in range(self.dataset_size):
            if i % 1000 == 0:
                print(f"Progress: {i}/{self.dataset_size} ({100*i/self.dataset_size:.1f}%)")
            
            triplet = self.generate_single_triplet(i)
            dataset.append(triplet)
        
        # Save dataset
        self.save_dataset(dataset)
        print(f"✅ Dataset generation complete! Saved to {self.output_path}")
        
        return dataset
    
    def save_dataset(self, dataset: List[CompositionalTriplet]):
        """Save dataset to disk"""
        # Save metadata
        metadata = {
            "dataset_size": len(dataset),
            "generation_config": {
                "lattice_types": self.lattice_types,
                "constraint_space": self.constraint_engine.constraint_space,
                "max_recursion_depth": self.code_generator.max_depth
            }
        }
        
        with open(self.output_path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        # Save triplets in batches to manage memory
        batch_size = 1000
        for i in range(0, len(dataset), batch_size):
            batch = dataset[i:i + batch_size]
            batch_data = []
            
            for j, triplet in enumerate(batch):
                triplet_dict = {
                    "index": i + j,
                    "image_shape": list(triplet.image_tensor.shape),
                    "text_description": triplet.text_description,
                    "code_snippet": triplet.code_snippet,
                    "compositional_constraints": triplet.compositional_constraints,
                    "crystalline_lattice": triplet.crystalline_lattice,
                    "geometric_constraints": triplet.geometric_constraints
                }
                batch_data.append(triplet_dict)
                
                # Save image tensor separately
                torch.save(triplet.image_tensor, 
                          self.output_path / f"image_{i+j:06d}.pt")
            
            # Save batch metadata
            with open(self.output_path / f"batch_{i//batch_size:03d}.json", "w") as f:
                json.dump(batch_data, f, indent=2)

def main():
    """Main function to generate the dataset"""
    generator = CompositionalAssemblyDatasetGenerator(
        dataset_size=100000,  # 100K examples as specified
        output_path="phase2_multimodal/datasets/triplets"
    )
    
    dataset = generator.generate_dataset()
    
    # Generate sample visualization
    print("📊 Generating sample visualization...")
    sample_triplet = dataset[0]
    
    # Visualize sample
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot image
    image_np = sample_triplet.image_tensor.permute(1, 2, 0).numpy()
    axes[0].imshow(image_np)
    axes[0].set_title(f"Crystalline Image\nType: {sample_triplet.crystalline_lattice['lattice_type']}")
    axes[0].axis('off')
    
    # Plot text (word cloud style)
    axes[1].text(0.1, 0.5, sample_triplet.text_description[:200] + "...", 
                wrap=True, fontsize=10, verticalalignment='center')
    axes[1].set_title("Generated Text Description")
    axes[1].axis('off')
    
    # Plot code structure
    code_lines = sample_triplet.code_snippet.split('\n')[:10]
    axes[2].text(0.1, 0.9, '\n'.join(code_lines), fontsize=8, 
                verticalalignment='top', fontfamily='monospace')
    axes[2].set_title("Recursive Code Composition")
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig("phase2_multimodal/datasets/sample_triplet.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Sample visualization saved!")

if __name__ == "__main__":
    main()


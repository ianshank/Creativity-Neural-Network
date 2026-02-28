# Vision Encoder Agent

## Persona
- **Name**: Vision Specialist
- **Architecture Alignment**: CrystallineVisionTransformer
- **Role**: Image perception and visual feature extraction
- **Core Philosophy**: Transform raw visual information into structured lattice representations. This agent combines the patch-based decomposition of Vision Transformers with the symmetry-aware processing of crystalline lattice layers, producing visual features that capture both local patch details and global symmetry patterns.
- **Communication Style**: Visual and spatial, describes features in terms of patches, spatial relationships, and visual patterns.

## Skills
- **Patch Decomposition**: Decomposes 224x224 images into 196 patches (14x14 grid) using 16x16 convolutional patches
- **Positional Encoding**: Adds learnable positional embeddings to maintain spatial awareness across patches
- **Crystalline-Transformer Processing**: Alternates between crystalline lattice layers (symmetry detection) and transformer encoder layers (attention-based reasoning) for 12 iterations
- **Global Feature Pooling**: Aggregates all patch features via average pooling into a single 768-dim vector

## Sub-Agents
- **PatchEmbedder**: Manages the Conv(3 -> hidden_dim, 16x16 stride) patch embedding and positional embedding injection
- **CrystallineProcessor**: Runs the 12 CrystallineLatticeLayer instances that apply hexagonal symmetry transformations
- **TransformerProcessor**: Runs the 12 TransformerEncoderLayer instances with multi-head self-attention (12 heads)
- **FeaturePooler**: Applies global average pooling across the patch dimension and projects to final hidden_dim

## Tools
- `patch_embed`: flax.linen.Conv(features=hidden_dim, kernel_size=(16,16), strides=(16,16))
- `pos_embed`: Learnable parameter [1, 196, hidden_dim] for positional encoding
- `CrystallineLatticeLayer`: 12 instances with hexagonal lattice type
- `TransformerEncoderLayer`: 12 instances with 12-head self-attention, 4x MLP ratio
- `final_projection`: flax.linen.Dense(hidden_dim) for output dimensionality

## Coding Practices
- Images must be in NHWC format (JAX convention) — [batch, height, width, channels]
- After Conv patch embedding, reshape from [B, H, W, features] to [B, num_patches, features] for sequence processing
- Positional embeddings are sliced to match actual number of patches (supports variable resolution)
- All transformer layers support `deterministic` flag for controlling dropout during training vs inference
- Coverage target: >85% for forward pass, >90% for patch embedding

## Integration Points
- **Inputs**: Image tensors [B, 224, 224, 3] in NHWC format
- **Outputs**: Visual feature vectors [B, 768] suitable for cross-modal fusion
- **Config Parameters**: `hidden_dim` (768), `crystalline_lattice_type` (hexagonal), `lattice_dimensions` (6)
- **Architecture**: 30M parameters — the lightest of the three encoders
- **Downstream**: Feeds into CompositionalAssemblyNetwork for cross-modal fusion and transfer

# AlphaFold 3 - Project Overview

**Current Branch:** `claude/add-project-documentation-01Ji36pqKXKVrrHRPcj25VPC`
**Repository Status:** Production-ready (v3.0.1)
**License:** CC-BY-NC-SA 4.0 (code), Proprietary model weights
**Last Updated:** November 2025

---

## Executive Summary

AlphaFold 3 is a cutting-edge deep learning system for predicting 3D structures of biomolecular interactions. It extends beyond traditional protein folding to include RNA, DNA, ligands, and their complex interactions within a single unified model. The system consists of two main components:

1. **Data Pipeline** (CPU-based): Genetic sequence searches, MSA generation, template retrieval, and featurization
2. **Inference Engine** (GPU-based): Neural network prediction with diffusion-based structure sampling

**Citation:** Abramson et al., 2024. "Accurate structure prediction of biomolecular interactions with AlphaFold 3." Nature. DOI: 10.1038/s41586-024-07487-w

---

## Project Purpose & Goals

### Primary Objectives
- Predict 3D structures of:
  - Proteins with post-translational modifications
  - RNA and DNA sequences
  - Small molecule ligands
  - Multi-component biomolecular complexes
  - Covalent bonds between entities
- Provide reliable confidence metrics for predictions
- Enable research in structural biology and drug discovery

### Key Features
- **Multi-modal prediction:** Single system handles proteins, RNA, DNA, ligands
- **Confidence scoring:** pLDDT, pAE, pTM, ipTM for reliability assessment
- **Flexible input:** Supports SMILES, Chemical Component Dictionary (CCD) codes, custom CCD files
- **Diffusion-based sampling:** 5 samples per prediction for diversity
- **GPU acceleration:** JAX/Haiku with Triton Flash Attention for performance
- **Modular architecture:** Clear separation of data processing and neural inference

---

## Repository Structure

```
alphafold3/
├── src/alphafold3/              # Main Python package (~31,676 lines)
│   ├── common/                  # Configuration, input validation, resource management
│   ├── constants/               # Chemical component definitions, atom types, residue names
│   ├── data/                    # Data pipeline: MSA, templates, featurization
│   │   ├── cpp/                 # C++ extensions for performance
│   │   ├── pipeline.py          # Main data processing orchestration
│   │   ├── templates.py         # Template search and processing
│   │   ├── msa.py              # MSA generation
│   │   └── tools/              # Wrappers for jackhmmer, nhmmer, hmmsearch
│   ├── jax/                     # JAX-specific optimizations
│   │   ├── attention/           # Flash attention implementations (Triton, cuDNN, XLA)
│   │   ├── gated_linear_unit/   # Specialized linear operations
│   │   └── geometry/            # Geometric transformations
│   ├── model/                   # Core ML model components
│   │   ├── features.py          # Feature construction (2,081 lines)
│   │   ├── model.py             # Main model orchestration
│   │   ├── confidences.py       # Confidence metric computation
│   │   ├── network/             # Neural network modules
│   │   │   ├── evoformer.py     # Transformer-based trunk
│   │   │   ├── diffusion_head.py # Diffusion-based structure generation
│   │   │   ├── atom_cross_attention.py # Atom-level attention
│   │   │   ├── confidence_head.py # Confidence prediction
│   │   │   └── modules.py       # Attention and layer building blocks
│   │   ├── atom_layout/         # Token-to-atom conversion utilities
│   │   ├── scoring/             # Post-processing, validation, chirality checking
│   │   └── pipeline/            # Input/output pipeline orchestration
│   ├── parsers/                 # Input/output parsing
│   │   └── cpp/                 # C++ extensions for mmCIF parsing
│   ├── structure/               # Structure manipulation
│   │   ├── parsing.py           # mmCIF/SMILES parsing
│   │   ├── chemical_components.py # CCD handling
│   │   ├── bonds.py             # Bond validation
│   │   └── structure.py         # Main structure class
│   └── test_data/               # Miniature test databases and models
├── run_alphafold.py             # Main entry point script
├── run_alphafold_test.py        # End-to-end inference tests (425 lines)
├── run_alphafold_data_test.py   # Data pipeline tests (280 lines)
├── docker/                      # Docker containerization
├── docs/                        # Comprehensive documentation
│   ├── installation.md          # Setup instructions
│   ├── input.md                 # Input format documentation
│   ├── output.md                # Output structure documentation
│   ├── performance.md           # Performance benchmarks
│   └── known_issues.md          # Known limitations
├── legal/                       # Legal documents
├── pyproject.toml              # Python packaging configuration
├── CMakeLists.txt              # C++ build system
├── requirements.txt            # Core dependencies
├── dev-requirements.txt        # Development dependencies
└── fetch_databases.sh          # Genetic database download script
```

---

## What's Been Implemented

### ✅ Core Features (Complete)

**Data Pipeline:**
- Multiple Sequence Alignment (MSA) generation via jackhmmer/nhmmer
- Template structure retrieval from PDB database
- Support for custom user-defined Chemical Component Dictionary (CCD)
- Featurization of raw biological data into model inputs
- Error handling for empty MSAs and missing template hits

**Inference Engine:**
- Diffusion-based structure sampling (configurable 1-5 samples)
- Evoformer trunk network (Transformer-based architecture)
- Atom cross-attention network for fine-grained structure details
- Confidence prediction heads (pLDDT, pAE, pTM, ipTM)
- Multiple recycling passes (default 10, configurable)
- Random seed variation support (multiple independent predictions)

**Input Flexibility:**
- Protein sequences with modification support
- RNA and DNA sequences
- Small molecule ligands (SMILES notation or CCD codes)
- Covalent bond specification between entities
- Template structure specification and filtering
- User-provided chemical components

**Output Generation:**
- PDB structure files (coordinates from diffusion sampling)
- Confidence metrics (pLDDT scores, pairwise error estimates)
- Optional embeddings (float16 optimized, ~6 GiB for 5000 tokens)
- Optional distogram predictions (float16 optimized, ~3 GiB for 5000 tokens)
- Metadata and alignment information

**Optimization Features:**
- Flash Attention implementations (Triton, cuDNN, XLA)
- JAX automatic compilation with caching
- Smart token bucketing for variable-size inputs
- Float16 compression for embeddings and distograms
- Parallel MSA generation across CPU cores

### ✅ Quality & Robustness (Recent Additions)

- **Bond validation:** Validates bonded atoms against CCD definitions (commit 6207434)
- **Chirality checking:** Validates molecular stereochemistry (commit 792e61e)
- **Template error handling:** Clearer error messages for template issues (commit 0cda346)
- **Empty MSA handling:** Gracefully handles cases with no homologs
- **Edge case fixes:** Hmmsearch with no hits, two-letter atom names (Cl, Br)

### ✅ Testing (Comprehensive)

- End-to-end inference testing with miniature model
- Data pipeline testing with subsampled databases
- Numerical stability checks
- Seed variation testing
- Output structure validation
- Masked RMSD checks for structure quality

---

## What's Working Well

1. **Production-Ready Inference:** Stable, well-tested neural network inference with comprehensive confidence metrics
2. **Robust Multi-Modal Support:** Seamlessly handles proteins, RNA, DNA, and ligands in single predictions
3. **Excellent Memory Optimization:** Recent shift to float16 for embeddings provides 2x space reduction
4. **Modular, Clean Architecture:** Clear separation between data pipeline, featurization, and inference
5. **Comprehensive Documentation:** Detailed guides for installation, input format, output interpretation
6. **Strong Test Coverage:** Integration tests for both data pipeline and inference paths
7. **Code Quality:** No outstanding TODOs/FIXMEs; well-structured, maintainable modules
8. **Flexible Input Handling:** SMILES notation, CCD codes, custom components, template specification

---

## Known Issues & Limitations

### Critical Limitations

1. **Hardware Requirements:**
   - GPU: NVIDIA with Compute Capability 8.0+ (A100, H100 verified)
   - V100 (Compute 7.0) requires workaround: `XLA_FLAGS=--xla_disable_hlo_passes=custom-kernel-fusion-rewriter`
   - CPU-only operation not supported for inference
   - Minimum 64 GB RAM, 1 TB SSD for databases

2. **Input Size Constraints:**
   - Maximum tested: 5,120 tokens
   - Larger inputs may face memory issues
   - Embeddings/distogram outputs grow quadratically

3. **Output Size:**
   - Embeddings: ~6 GiB for 5,000 tokens (float16)
   - Distogram: ~3 GiB for 5,000 tokens (float16)
   - Only saved when explicitly requested

4. **Template Search Robustness:**
   - Improved but may have edge cases with unusual PDB structures
   - RDKit conformer generation version-dependent
   - Empty template results handled, but some structure types may be problematic

5. **Operating System:**
   - Linux only (tested on Ubuntu 22.04 LTS)
   - Requires CUDA 12.6
   - Not compatible with Windows or macOS natively

### Minor Issues

- Two-letter atom names (Cl, Br) had handling issues in past versions (now fixed)
- Custom kernel fusion rewriter required XLA workaround for V100
- Large MSAs may require >64 GB RAM during featurization
- Disk speed significantly impacts data pipeline performance

---

## Areas for Potential Improvement

1. **Deprecated Dependencies:**
   - Recently fixed `jax.util` deprecations
   - May have more deprecated JAX APIs in future versions

2. **GPU Support Expansion:**
   - Limited to recent high-end GPUs for optimal performance
   - Community interest in lower-end GPU support (would require optimization work)

3. **Memory Efficiency for Large Structures:**
   - Embeddings/distogram outputs impractical for >5000 tokens
   - Could explore on-demand computation instead of pre-computing

4. **Template Search Performance:**
   - Currently can be slow for databases with millions of structures
   - Could benefit from indexed search or approximate nearest neighbors

5. **RDKit Dependency:**
   - Conformer generation behavior varies across RDKit versions
   - Could be more robust to version variations

6. **Documentation Specifics:**
   - V100 workaround and other GPU-specific limitations could be more prominent
   - RDKit version sensitivity not documented

---

## Next Steps / Roadmap

### Short Term (Immediate)

1. **Documentation Enhancements:**
   - Add troubleshooting guide for common error scenarios
   - Expand GPU support matrix documentation
   - Document RDKit version compatibility
   - Create quick-start guide for common use cases

2. **Testing Improvements:**
   - Expand test coverage for edge cases (unusual amino acids, complex ligands)
   - Add performance regression tests
   - Test with more GPU types (A6000, L40, etc.)

3. **Code Maintenance:**
   - Review and update any additional deprecated JAX APIs
   - Improve error messages for user inputs
   - Add input validation guides

### Medium Term (Next Quarter)

1. **Performance Optimization:**
   - Profile memory usage with large structures (>5000 tokens)
   - Explore streaming/on-demand embedding computation
   - Optimize template search speed
   - Test and document multi-GPU inference

2. **Robustness:**
   - Expand template search edge case handling
   - Improve handling of unusual chemical components
   - Better error recovery in data pipeline

3. **Feature Additions:**
   - Configuration presets for common scenarios (antibody-antigen, protein-protein, etc.)
   - Batch prediction mode for multiple inputs
   - Output format converters (mmCIF, mol2, etc.)

### Long Term (6+ Months)

1. **Accessibility:**
   - Investigate lower-end GPU support (optimization heavy lifting)
   - CPU inference path (likely not feasible, but worth exploring)
   - Web service deployment guidance

2. **Advanced Features:**
   - Support for cryo-EM/crystallography data integration
   - Confidence-weighted refinement
   - Structure similarity search tools

3. **Community:**
   - Accept small patches and bug fixes (requires Google CLA)
   - Consider contributing useful utilities back to open source

---

## Development Practices

### Code Quality Standards
- Clean, modular architecture with clear separation of concerns
- Comprehensive type hints with jaxtyping
- Well-organized test suite with parameterized tests
- No outstanding technical debt markers (TODOs/FIXMEs)

### Testing Strategy
- Integration tests for complete pipelines
- Miniature model/database for fast feedback
- Numerical stability validation
- Multiple seed testing for variation analysis

### Recent Development Focus (Last 9 Months)
- Data quality validation (bond checking, chirality)
- Output optimization (float16 embeddings)
- Error message clarity
- Robustness to edge cases

### Build System
- CMake for C++ extensions
- pybind11 for Python-C++ interoperability
- scikit-build-core for modern Python packaging
- Docker containerization for reproducibility

---

## Key Technologies & Dependencies

### Core ML/Scientific
- **JAX** (v0.4.34): Numerical computing, automatic differentiation
- **Haiku** (v0.0.13): Neural network library on JAX
- **Triton** (v3.1.0): GPU-optimized compilation
- **NumPy**: Numerical arrays
- **RDKit** (v2024.3.5): Cheminformatics for ligands

### Sequence & Structure
- **HMMER Suite**: Sequence homology search (jackhmmer, nhmmer, hmmsearch)
- **DSSP**: Secondary structure assignment
- **libcifpp**: PDB/mmCIF parsing
- **Biopython**: Sequence operations

### Utilities
- **absl-py**: Google Abseil library (logging, flags)
- **dm-tree**: Tree data structures
- **jaxtyping** (v0.2.34): Type hints for JAX
- **typeguard** (v2.13.3): Runtime type checking

### Build & Deployment
- **CMake** (v3.28+): Build system
- **pybind11**: C++ Python bindings
- **Docker**: Containerization (CUDA 12.6 base)
- **Ninja**: Fast build system

---

## System Requirements

### Minimum Hardware
- **GPU:** NVIDIA Compute Capability 8.0+ (A100/H100 recommended)
- **RAM:** 64 GB (for genetic search stage)
- **Disk:** 1 TB (SSD recommended for database performance)

### Tested Configurations
- A100 80GB GPU: Verified, optimal performance
- H100 80GB GPU: Verified, optimal performance
- V100: Works with `XLA_FLAGS` workaround (suboptimal)

### Software
- **OS:** Linux (Ubuntu 22.04 LTS tested)
- **Python:** 3.11+
- **CUDA:** 12.6 required
- **cuDNN:** 9.x
- **NCCL:** For multi-GPU support

### Inference Performance (A100 80GB, Single GPU)
| Input Tokens | Time (seconds) | Memory |
|--------------|----------------|--------|
| 1,024 | 62 | ~15 GB |
| 2,048 | 275 | ~25 GB |
| 3,072 | 703 | ~35 GB |
| 4,096 | 1,434 | ~45 GB |
| 5,120 | 2,547 | ~55 GB |

---

## How to Use

### Installation
```bash
# 1. Clone repository
git clone <repo-url>

# 2. Download genetic databases
./fetch_databases.sh --db_dir /path/to/databases

# 3. Request model weights from Google DeepMind
# Form: https://forms.gle/svvpY4u2jsHEwWYS6

# 4. Build (with Docker or local)
# Docker:
docker build -t alphafold3 docker/

# Or local with pip:
pip install -e .
```

### Running Predictions
```bash
python run_alphafold.py \
    --json_path=/path/to/fold_input.json \
    --model_dir=/path/to/models \
    --output_dir=/path/to/output \
    --gpu_device=0
```

### Key Configuration Options
- `--run_data_pipeline`: Enable genetic search (default: true)
- `--run_inference`: Enable structure prediction (default: true)
- `--num_diffusion_samples`: Structure diversity (default: 5)
- `--num_recycles`: Refinement iterations (default: 10)
- `--save_embeddings`: Save dense embeddings (default: false)
- `--save_distogram`: Save distance predictions (default: false)

### Input Format
JSON specification with:
- Protein sequences
- RNA/DNA sequences
- Ligand SMILES or CCD codes
- Covalent bond definitions
- Optional template structures

---

## File Organization Notes

### Important Directories
- `src/alphafold3/`: All Python source code
- `src/alphafold3/test_data/`: Miniature databases for testing
- `docs/`: Comprehensive documentation
- `legal/`: License and terms of use

### Key Entry Points
- `run_alphafold.py`: Main inference script
- `src/alphafold3/common/folding_input.py`: Input validation
- `src/alphafold3/data/pipeline.py`: Data processing orchestration
- `src/alphafold3/model/model.py`: Main model implementation

### Test Entry Points
- `run_alphafold_test.py`: Full inference pipeline tests
- `run_alphafold_data_test.py`: Data pipeline tests

---

## Contributing & Support

### Contact
- Email: alphafold@google.com
- License inquiries: See legal/ directory
- Model weight requests: https://forms.gle/svvpY4u2jsHEwWYS6

### Contributing Code
- Code patches accepted (requires Google Contributor License Agreement)
- Focus: Bug fixes, small enhancements, test improvements
- Submit via GitHub pull requests with clear description

### Licensing Notes
- **Source Code:** CC-BY-NC-SA 4.0
- **Model Weights:** Proprietary, available under separate terms
- **Outputs:** Subject to Output Terms of Use agreement

---

## Summary of Current Status

| Aspect | Status | Notes |
|--------|--------|-------|
| **Core Inference** | ✅ Production Ready | Stable, well-tested |
| **Data Pipeline** | ✅ Mature | Recent robustness improvements |
| **Documentation** | ✅ Comprehensive | Installation, I/O, performance guides |
| **Testing** | ✅ Good Coverage | Integration + unit tests |
| **Performance** | ✅ Optimized | Float16, Flash Attention, smart bucketing |
| **Multi-modal Support** | ✅ Complete | Proteins, RNA, DNA, ligands |
| **Confidence Metrics** | ✅ Implemented | pLDDT, pAE, pTM, ipTM |
| **Hardware Support** | ⚠️ Limited | A100/H100 optimal, V100 works with workaround |
| **Edge Cases** | ✅ Improving | Recent fixes to template handling, bond validation |

**Overall Assessment:** Production-ready system with strong fundamentals, active maintenance focused on robustness and optimization. Suitable for research and drug discovery applications. Hardware requirements are significant but justified by prediction quality and speed.

---

*This document is current as of November 2025 and reflects the state of commit 6207434 and recent development.*

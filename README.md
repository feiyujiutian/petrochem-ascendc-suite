# petrochem-ascendc-suite

Ascend C operator implementations for the 2nd Petrochemical & Chemical Industry AI Innovation Competition (Operator Track, Ascend 910B / CANN).

Team: **一切奇迹的起点** (Final Leaderboard **#9**, 13/13 validated tasks included; `FFT3DBatchComplex` is omitted as excluded).

## Included Operators

### Molecular Dynamics & Equivariant Geometry
- `01_neighborlistpbcfixedk` — `NeighborListPbcFixedK`: Periodic boundary fixed-K neighbor search
- `03_sphericalharmonicsylm` — `SphericalHarmonicsYlm`: Real spherical harmonics evaluation
- `04_radialbasisbatch` — `RadialBasisBatch`: Batched radial basis expansion
- `05_cgtensorproduct` — `CGTensorProduct`: Clebsch-Gordan equivariant tensor product
- `10_bodysliceextract` — `BodySliceExtract`: Volumetric body slice extraction

### Graph Neural Networks
- `02_meshedgemessagepassing` — `MeshEdgeMessagePassing`: Edge-centric message aggregation on irregular meshes
- `14_edgeindexcoalesce` — `EdgeIndexCoalesce`: Sparse edge index sorting and coalescing

### Time Series & Calibration
- `06_revinnorm` — `RevINNorm`: Reversible instance normalization
- `07_bucketpackmask` — `BucketPackMask`: Sequence bucket packing and attention mask construction
- `08_patchembedoverlap` — `PatchEmbedOverlap`: Overlapping patch embedding extraction
- `09_slidingwindowgather` — `SlidingWindowGather`: Batched sliding-window gather
- `12_quantscalecalib` — `QuantScaleCalib`: Per-channel quantization scale and zero-point calibration

### Matrix Compute
- `11_sgemmfp16cube` — `SgemmFp16Cube`: FP16-split Cube-emulated SGEMM

## Quick Start

Each subdirectory is a self-contained Ascend C project (`kernel.asc`, `main.asc`, `CMakeLists.txt`, `run.sh`, `sample.py`, `reference.py`, `requirements.txt`, `README.md`).

On an Ascend 910B host with CANN initialized:

```bash
cd 06_revinnorm
bash run.sh
```

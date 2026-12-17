# DrivAerML Mesh Decimation

I trained a geometry-based surrogate to predict surface pressure, wall shear stress, and drag on the public DrivAerML vehicle benchmark.

## Approach

I decimated each surface mesh, extracted cell geometry, and carried the reference CFD fields onto the reduced mesh. I trained a Transolver++ model at each resolution and used its surface-field predictions to estimate drag. A residual head learned a correction from a separate set of DrivAerML drag labels.

## Results

The experiments used a stratified split of 484 DrivAerML cases, with 49 cars held out for testing. I trained a separate model for 300 epochs at each mesh resolution and evaluated it at that resolution. The reduction percentage is the fraction of mesh cells removed.

### Surface pressure and wall shear stress

Relative L₂ error on the 49 test cars. The reference fields and cell sampling are specific to each mesh resolution.

| Cells removed | Pressure coefficient | Streamwise shear (x) | Shear (y) | Shear (z) |
| ---: | ---: | ---: | ---: | ---: |
| 55% | 7.23% | 9.81% | 13.44% | 11.97% |
| 85% | 8.06% | 10.75% | 15.65% | 12.63% |
| 99% | 10.67% | 14.09% | 22.85% | 16.98% |

![CFD reference, model prediction, and absolute pressure-coefficient error on a DrivAerML test car](assets/drivaerml-pressure-comparison.png)

*Pressure coefficient on one held-out DrivAerML car at 85% mesh reduction.*

### Drag estimation

I integrated the predicted pressure and shear fields to estimate the drag coefficient, then trained a residual head on a separate DrivAerML subset to correct that estimate. Both predictions were compared with the original CFD drag coefficients on the test cars. One drag count is 0.001 in drag coefficient.

| Cells removed | Integrated MAE (drag counts) | Corrected MAE (drag counts) | Integrated R² | Corrected R² |
| ---: | ---: | ---: | ---: | ---: |
| 55% | 8.7 | 5.3 | 0.879 | 0.952 |
| 85% | 12.9 | 5.1 | 0.771 | 0.947 |
| 99% | 39.2 | 6.5 | −0.762 | 0.932 |

![Scatter plots comparing integrated and residual-corrected drag with CFD references at three mesh resolutions](assets/drivaerml-drag-correction.png)

## Implementation

```mermaid
flowchart LR
    A[DrivAerML surface meshes] --> B[Mesh features and CFD targets]
    B --> C[Transolver++ training]
    B --> E[Held-out evaluation]
    C --> D[Model checkpoint]
    D --> E
    D --> F[Fine-tuning]
    D --> G[Inference on a new mesh]
```

- **Mesh preprocessing and data loading.** Carry pressure and wall shear fields through mesh decimation, extract cell centers, normals, and areas, and cache the results by run and reduction factor. The data module uses manifest-based splits and fits normalization on the training partition. [Preprocessing](src/preprocess.py), [data module](src/data_module.py), [normalization statistics](src/utils.py)
- **Training on large meshes.** The attention model groups mesh cells into learned slices. Sequence parallelism splits a mesh across GPUs and aggregates slice statistics across ranks. Activation checkpointing trades recomputation for lower memory use during training. [Model](src/Transolver_plus.py), [training entry point](main.py)
- **Geometry normalization.** An optional model profile centers each mesh and scales it isotropically by its bounding box. The model also receives the original scale as a conditioning feature. [Transforms](src/pyg_dataset.py), [bounding-box model profile](configs/model/transolver_bboxnorm.yaml)
- **Adapting a checkpoint.** Fine-tuning can freeze the backbone or train selected decoder blocks. The model can give pressure and shear separate output heads or independent final transformer blocks. [Fine-tuning entry point](main.py), [optimizer options](configs/optimizer/adamw.yaml), [model options](configs/model/transolver.yaml)
- **Drag estimation and evaluation.** Integrate pressure and shear over the surface for a physical drag estimate. An optional regression head learns a correction to that estimate. Evaluation reports field errors and compares drag against CFD labels when available. [Drag integration](src/utils.py), [Lightning module](src/transolver_module.py)
- **Inference on a new geometry.** Load a trained checkpoint, reuse its normalization statistics, and predict fields from an STL or VTP surface. Save predictions as NumPy arrays for post-processing. [Inference entry point](inference.py)

## Running the pipeline

<details>
<summary>Environment, data preparation, and example commands</summary>

### Setup

Run commands from the repository root. Use Python 3.12 for the local environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_setup.py
```

The CUDA 12.4 Docker setup uses NVIDIA Container Toolkit on Linux.

```bash
docker compose -f .devcontainer/docker-compose.yml run --rm --build transolverplus bash
```

Inside the container, run the same data preparation and model commands below.

### Prepare DrivAerML

The [public DrivAerML release](https://huggingface.co/datasets/neashton/drivaerml) provides surface meshes, per-case drag coefficients, and [official benchmark splits](https://caemldatasets.org/drivaerml/#splits). It is distributed separately under CC BY-SA 4.0.

Download the split manifest, the boundary VTPs, and their constant-reference force tables. The full surface dataset takes hundreds of gigabytes. These commands use the Hugging Face `hf` CLI installed with the Python dependencies.

```bash
hf download neashton/drivaerml splits/manifest.json --repo-type dataset --local-dir data/drivaerml
hf download neashton/drivaerml --repo-type dataset --local-dir data/drivaerml \
    --include 'run_*/boundary_*.vtp'
hf download neashton/drivaerml --repo-type dataset --local-dir data/drivaerml \
    --include 'run_*/force_mom_constref_*.csv'
python prepare_drivaerml.py
```

The preparation script reads the `full` split by default. It writes `data/split_manifest.json` with integer run IDs for `train`, `val`, and `test`, and combines the corresponding `Cd` values into `data/driv_drag/combined_runs.csv`. To use another official split, run `python prepare_drivaerml.py --regime <name>` and switch to a fresh cache with `data.params.cache_dir=.cache_<name>` on model commands. If the dataset is stored elsewhere, set `--data-dir` when preparing it and override `data.params.data_dir` when running the model.

Mesh preprocessing is cached on first use. Training-split normalization statistics are computed locally in the same cache directory. Use a fresh cache when changing datasets or split manifests.

### Train and evaluate

```bash
python main.py mode=train
python main.py mode=test checkpoint.filename=best.ckpt evaluation.save_metrics=true
```

Checkpoints go to `checkpoints/drivaerml/run_<date>_<epochs>epochs/`. Evaluation selects the latest training run by default. Pin a specific run with `checkpoint.run_folder`. Set `checkpoint.resume_path` to a `last.ckpt` file to resume training with its optimizer and scheduler state.

Use Hydra overrides to change the mesh reduction or the number of epochs.

```bash
python main.py training.epochs=50 data.params.reduction=0.95
```

The reduction is the fraction of mesh cells removed. By default the program selects CUDA when available and otherwise uses CPU. For smaller CPU runs, reduce the mesh size and model width, and use matching overrides whenever you load the resulting checkpoint. For sequence parallelism on four CUDA devices, use `torchrun`.

```bash
python -m torch.distributed.run --nproc_per_node=4 main.py mode=train num_gpus=4
```

### Fine-tune

Warm-start from a checkpoint you trained on DrivAerML. Replace the checkpoint path with the actual file for your run.

```bash
python main.py mode=finetune \
    finetune.pretrained_path=checkpoints/drivaerml/run_YYYY-MM-DD_300epochs/best.ckpt \
    finetune.split=train optimizer.freeze_backbone=true \
    checkpoint.model_name=drivaerml_finetune
```

Use a named manifest partition to fine-tune on a subset. Keep evaluation cases out of the fine-tuning partition. To evaluate a fine-tuned checkpoint, set `checkpoint.model_name=drivaerml_finetune` and `checkpoint.run_folder` to its `finetune_...` directory.

### Inference

```bash
python inference.py inference.source=dataset inference.sample_idx=2
python inference.py inference.source=mesh inference.mesh_path=path/to/mesh.stl
```

Dataset inference takes a DrivAerML run ID and can compare predictions against the CFD labels. Mesh inference accepts STL or VTP input and uses the normalization statistics stored in the checkpoint. Predictions are saved to `outputs/inference/`. Set `inference.visualize=true` to display the predicted fields.

</details>

## References and terms

- Model architecture and upstream model code. [Transolver++ by THUML](https://github.com/thuml/Transolver_plus), [upstream MIT notice](LICENSE-THUML)
- Dataset and CFD reference quantities. [DrivAerML dataset card](https://huggingface.co/datasets/neashton/drivaerml), [DrivAerML paper](https://arxiv.org/abs/2408.11969)

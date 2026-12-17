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

## References

- Benchmark data and vehicle geometry. [DrivAerML dataset, CC BY-SA 4.0](https://huggingface.co/datasets/neashton/drivaerml), [DrivAerML paper](https://arxiv.org/abs/2408.11969)
- Model architecture. [Transolver++ by THUML](https://github.com/thuml/Transolver_plus)

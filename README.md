# PRF-CNN

PRF-CNN reconstructs pressure and velocity fields from 2D pore images and estimates permeability. This repository includes the pretrained model, a [synthetic dataset](data/synthetic-porous-media-dataset-v1.1.0.zip) of 2,000 images, and data for evaluating permeability predictions on synthetic and real-rock geometries.

## Quick start

Run these commands from the repository root using Python 3.12. Both scripts run on CPU.

```bash
python -m pip install -r requirements.txt
python predict.py
python evaluate.py
```

`predict.py` estimates permeability for the included example. `evaluate.py` uses saved predictions to compute test errors and repeat the calibration analysis.

To save the predicted fields for your own image, use a 400 × 400 NumPy array with 1 for pores and 0 for solids. The model assumes left-to-right flow across a 1 mm square.

```bash
python predict.py mask.npy --save fields.npz
```

The optional throat-width module requires PoreSpy, SciPy and scikit-image.

## Data sources

[Synthetic images by Fengrui Wang (CC BY 4.0)](https://github.com/WFreshmanDo/synthetic-porous-media-dataset) · [Rock images by Geng et al. (2024)](https://github.com/gengshaoyang/2D-porous-media-images)

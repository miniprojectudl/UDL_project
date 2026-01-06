# **Uncertainty in Deep Learning**

## Mini-project

This project reproduces the results of the paper [Deep Bayesian Active Learning with Image Data](https://arxiv.org/abs/1703.02910) and provides several extensions, including:

- Precise analytical inference
- Mean Field inference
- Experiments with outliers
- A tool for outlier punishment strategy

## Repository structure

- `main.py` - entry point; creates the experiment configuration and starts the active learning pipeline
- `config.py` - all the possible parameters and options are listed here
- `dataset.py` - custom dataset implementation for Active Learning
- `AL_pipeline.py` - implementation of the Active Learning loop with analytical and Mean Field inferences
- `acquisition_functions.py` - implementations of all the acquisition functions
- `model_cnn.py`, `eval.py`, `train.py` - model definition, training, and evaluation tools
- `noisy_mnist.py`, `outlier_score_model.py` - tools for the experiment with outliers


Main options to construct the experiment are listed in `config.py`. There you may choose

- acquisitions function type
- type of inference
- hyperparameters.

After the config is updated in `main.py` the experiment may be run.

## Running the experiment

```bash
python main.py
```

The environment information may be found in `requirements.txt`.

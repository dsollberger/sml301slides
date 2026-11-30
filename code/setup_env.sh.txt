#!/bin/bash
# One-time setup on the cluster. Run it on a LOGIN node (compute nodes usually have no internet):
#
#     bash setup_env.sh
#
# It creates a conda environment called "ishihara-env" with everything the notebook needs,
# and downloads the ResNet50 weights from HuggingFace so the batch job can run offline.

set -eo pipefail   # stop at the first error

ENV_NAME=ishihara-env

# Load the cluster's Anaconda module. The version differs between clusters:
# list the ones available with `module avail anaconda3` and use the same one in run_project.slurm.
module purge
module load anaconda3/2025.6
eval "$(conda shell.bash hook)"   # lets `conda activate` work inside a script

# conda-forge supplies Python and Graphviz (the `dot` program used by keras.utils.plot_model)
conda create --name "$ENV_NAME" --yes --channel conda-forge python=3.12 graphviz pydot
conda activate "$ENV_NAME"

# TensorFlow with the CUDA libraries it needs to use a GPU, plus everything else.
# TensorFlow 2.20, not 2.21: on Linux keras-hub needs tensorflow-text, which (Nov 2026) requires TF < 2.21
pip install "tensorflow[and-cuda]==2.20.*" -r requirements.txt

# Download ResNet50 into the HuggingFace cache (~/.cache/huggingface by default)
# so that the job can load it with HF_HUB_OFFLINE=1
python -c "
import keras_hub
preset = 'hf://keras/resnet_50_imagenet'
keras_hub.models.ResNetBackbone.from_preset(preset)
keras_hub.layers.ResNetImageConverter.from_preset(preset)
print('ResNet50 weights downloaded')
"

echo "Done. Submit the job with: sbatch run_project.slurm"

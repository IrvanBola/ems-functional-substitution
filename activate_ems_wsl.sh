#!/usr/bin/env bash

set -e

PROJECT_DIR="/mnt/c/Users/Irvan/Desktop/EMS"
MAMBA_EXE="$HOME/miniforge3/bin/mamba"
CONDA_INIT="$HOME/miniforge3/bin/activate"
ENV_NAME="ems-tf313"

if [ ! -f "$CONDA_INIT" ] || [ ! -f "$MAMBA_EXE" ]; then
  echo "No se encontro Miniforge en: $HOME/miniforge3"
  echo "Instala o revisa Miniforge antes de usar este activador."
  return 1 2>/dev/null || exit 1
fi

# Inicializa el shell hook de mamba para soportar scripts no interactivos.
eval "$("$MAMBA_EXE" shell hook --shell bash)"
mamba activate "$ENV_NAME"

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/python3.13/site-packages/tensorflow:${LD_LIBRARY_PATH:-}"
cd "$PROJECT_DIR"

echo "Entorno WSL listo."
echo "Proyecto : $PROJECT_DIR"
echo "Entorno  : $ENV_NAME"
echo "GPU TF   : activa si 'python -c \"import tensorflow as tf; print(tf.config.list_physical_devices('\"'\"'GPU'\"'\"'))\"' muestra una GPU."

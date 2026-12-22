pip install --upgrade pip
pip install PyNvVideoCodec
python -c "import PyNvVideoCodec, torch; print('OK', torch.__version__, torch.cuda.is_available())"
nvidia-smi --query-gpu=driver_version --format=csv,noheader
python --version


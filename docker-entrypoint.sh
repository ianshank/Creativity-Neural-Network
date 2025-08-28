#!/bin/bash
set -e

# Docker entrypoint script for Creativity Neural Network

echo "🧬 Creativity Neural Network Container"
echo "======================================"

# Check if model weights exist
if [ -d "/home/app/weights" ] && [ "$(ls -A /home/app/weights 2>/dev/null)" ]; then
    echo "✅ Model weights found in /home/app/weights"
    export MODEL_WEIGHTS_PATH="/home/app/weights"
else
    echo "ℹ️  No model weights found. Using random initialization."
fi

# Check if custom config exists
if [ -f "/home/app/configs/model_config.yaml" ]; then
    echo "✅ Custom config found: /home/app/configs/model_config.yaml"
    export MODEL_CONFIG_PATH="/home/app/configs/model_config.yaml"
else
    echo "ℹ️  Using default model configuration."
fi

# Set up environment
export PYTHONPATH="/home/app/src:${PYTHONPATH}"

# Display system info
echo ""
echo "🖥️  System Information:"
echo "   Python version: $(python --version)"
echo "   PyTorch version: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'Not installed')"
echo "   Device: $(python -c 'from creativity_nn.utils import get_device; print(get_device())' 2>/dev/null || echo 'cpu')"
echo ""

# Handle different command modes
case "$1" in
    "demo")
        echo "🚀 Running demo inference..."
        exec python -c "
from creativity_nn import CompositionalAssemblyNetwork, AssemblyConfig
from creativity_nn.utils import create_sample_data, get_device
import torch

config = AssemblyConfig(total_parameters=10000)  # Small for demo
model = CompositionalAssemblyNetwork(config).to(get_device())
data = create_sample_data(batch_size=1, image_size=(3, 32, 32))
data = {k: v.to(get_device()) if isinstance(v, torch.Tensor) else v for k, v in data.items()}

model.eval()
with torch.no_grad():
    outputs = model(data)
    
print('✅ Demo inference completed successfully!')
print(f'Outputs: {list(outputs.keys())}')
"
        ;;
    "test")
        echo "🧪 Running tests..."
        exec python -m pytest tests/ -v
        ;;
    "jupyter")
        echo "📓 Starting Jupyter Lab..."
        exec jupyter lab --port=8888 --no-browser --allow-root --ip=0.0.0.0
        ;;
    "bash")
        echo "🐚 Starting interactive bash shell..."
        exec /bin/bash
        ;;
    "python")
        shift
        echo "🐍 Running Python with args: $*"
        exec python "$@"
        ;;
    *)
        # Default behavior - run the provided command
        echo "🏃 Running command: $*"
        exec "$@"
        ;;
esac

# Multi-stage Dockerfile for Creativity Neural Network
FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd --create-home --shell /bin/bash app
USER app
WORKDIR /home/app

# Copy requirements first for better caching
COPY --chown=app:app pyproject.toml ./
COPY --chown=app:app src/ ./src/
COPY --chown=app:app README.md ./

# Install package
RUN pip install --user -e .[inference]

# Add user local bin to PATH
ENV PATH="/home/app/.local/bin:${PATH}"

# Development stage
FROM base as development

# Switch to root for installing dev dependencies
USER root

# Install additional dev dependencies
RUN apt-get update && apt-get install -y \
    vim \
    htop \
    && rm -rf /var/lib/apt/lists/*

USER app

# Install development dependencies
COPY --chown=app:app pyproject.toml ./
RUN pip install --user -e .[dev,test]

# Copy all source files
COPY --chown=app:app . .

# Expose port for Jupyter notebooks
EXPOSE 8888

CMD ["bash"]

# Production inference stage
FROM base as production

# Copy only necessary files
COPY --chown=app:app src/ ./src/
COPY --chown=app:app pyproject.toml README.md ./

# Install only runtime dependencies
RUN pip install --user -e .

# Create directories for model weights and configs
RUN mkdir -p weights configs examples

# Set up entrypoint
COPY --chown=app:app docker-entrypoint.sh /home/app/
RUN chmod +x /home/app/docker-entrypoint.sh

ENTRYPOINT ["/home/app/docker-entrypoint.sh"]
CMD ["python", "-m", "creativity_nn.infer", "--help"]

# Jupyter notebook stage
FROM development as jupyter

# Copy examples
COPY --chown=app:app examples/ ./examples/

# Set up Jupyter
RUN pip install --user jupyter jupyterlab

# Configure Jupyter
RUN mkdir -p /home/app/.jupyter && \
    echo "c.NotebookApp.ip = '0.0.0.0'" > /home/app/.jupyter/jupyter_notebook_config.py && \
    echo "c.NotebookApp.open_browser = False" >> /home/app/.jupyter/jupyter_notebook_config.py && \
    echo "c.NotebookApp.allow_root = False" >> /home/app/.jupyter/jupyter_notebook_config.py

EXPOSE 8888

CMD ["jupyter", "lab", "--port=8888", "--no-browser", "--allow-root", "--ip=0.0.0.0"]

# Multi-architecture build support
FROM base as multi-arch
ARG TARGETPLATFORM
ARG BUILDPLATFORM

RUN echo "Building for $TARGETPLATFORM on $BUILDPLATFORM"

# Install platform-specific optimizations
RUN if [ "$TARGETPLATFORM" = "linux/arm64" ] ; then \
        echo "Installing ARM64 optimizations" ; \
        pip install --user torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu ; \
    elif [ "$TARGETPLATFORM" = "linux/amd64" ] ; then \
        echo "Installing AMD64 optimizations" ; \
        pip install --user torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu ; \
    fi

COPY --chown=app:app . .
RUN pip install --user -e .

CMD ["python", "-m", "creativity_nn.infer", "--help"]

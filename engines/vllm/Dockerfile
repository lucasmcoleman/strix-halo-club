FROM rocm/dev-ubuntu-24.04:7.2-complete

ENV ROCM_PATH=/opt/rocm
ENV PATH=/opt/rocm/llvm/bin:/opt/rocm/bin:${PATH}
ENV LD_LIBRARY_PATH=/opt/rocm/lib:/usr/local/lib
ENV PYTORCH_ROCM_ARCH=gfx1151
ENV HSA_NO_SCRATCH_RECLAIM=1
ENV DEBIAN_FRONTEND=noninteractive

# Python + build tools
RUN apt-get update -y && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev \
    git curl wget \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --break-system-packages --ignore-installed \
    "cmake>=3.26.1,<4" ninja wheel "setuptools>=77.0.3,<80.0.0" setuptools-scm \
    setuptools-rust packaging pybind11 Cython jinja2

# Rust toolchain — vLLM ships Rust extensions (rust/ workspace) as of 2026,
# required by setuptools-rust at build time
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
ENV PATH=/root/.cargo/bin:${PATH}

# Install nightly PyTorch for ROCm 7.2 — must happen BEFORE vLLM build
# so vLLM's setup.py detects ROCm and compiles the right C extensions
RUN pip install --break-system-packages --pre torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/nightly/rocm7.2

# Clone and build vLLM from source with ROCm support.
# --no-build-isolation: use the already-installed torch above (critical)
# VLLM_TARGET_DEVICE=rocm: force ROCm C extension compilation
# Branch dgemma (PR #45163): DiffusionGemma support — NOT yet merged to main
# as of 2026-06-10. Pinned to the PR head SHA. Once merged, drop the checkout.
RUN git clone --branch dgemma https://github.com/vllm-project/vllm.git /app/vllm \
    && cd /app/vllm && git checkout 297dd4331445

WORKDIR /app

# Regular (non-editable) install avoids sys.path confusion from editable installs
RUN VLLM_TARGET_DEVICE=rocm pip install --break-system-packages \
    --no-build-isolation -v /app/vllm

ENTRYPOINT ["python3", "-m", "vllm.entrypoints.openai.api_server"]

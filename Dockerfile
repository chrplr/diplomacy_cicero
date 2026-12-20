# Self-contained environment for Cicero and Diplodocus: Python 3.8, all pinned
# packages and the compiled C++ extensions. See README.md for usage.
#
#   docker build -t diplomacy_cicero .                              # CUDA 11.0
#   docker build -t diplomacy_cicero:cpu --build-arg TORCH_BUILD=cpu .

FROM ghcr.io/astral-sh/uv:0.11.7@sha256:240fb85ab0f263ef12f492d8476aa3a2e4e1e333f7d67fbdd923d00a506a516a AS uv

FROM ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd AS base
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates git curl unzip build-essential autoconf libtool \
        pkg-config libgoogle-glog-dev golang-go \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_NO_CACHE=1 \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    TORCH_INDEX=https://download.pytorch.org/whl/torch_stable.html
# For recompiling: needed by recent versions of gcc
ENV CXXFLAGS="-include cstdint -include stdexcept -Wno-error=maybe-uninitialized"
WORKDIR /opt/cicero

FROM base AS build
ARG TORCH_BUILD=cu110

# Python environment. The C++ code is compiled against the CPU build of torch.
RUN uv venv --python 3.8.20 /opt/venv \
    && uv pip install "torch==1.7.1+cpu" "torchvision==0.8.2+cpu" -f "$TORCH_INDEX"
COPY requirements.lock.txt ./
RUN uv pip install -r requirements.lock.txt

# protoc, matching the protobuf version in requirements.txt
RUN curl -fLo /tmp/protoc.zip https://github.com/protocolbuffers/protobuf/releases/download/v3.19.1/protoc-3.19.1-linux-x86_64.zip \
    && echo "4b18a69b3093432ee0531bc9bf3c4114f81bde1670ade2875f694180ac8bd7f6  /tmp/protoc.zip" | sha256sum -c - \
    && unzip -o /tmp/protoc.zip 'bin/*' 'include/*' -d /opt/venv \
    && rm /tmp/protoc.zip

COPY . .
RUN git submodule update --init --recursive
RUN export CMAKE_PREFIX_PATH="$(python -c 'import sys; print(sys.base_prefix)')" \
    && uv pip install --no-build-isolation -e ./thirdparty/github/fairinternal/postman/nest/ \
    && make -C thirdparty/github/fairinternal/postman compile_slow \
    && uv pip install --no-build-isolation -e ./thirdparty/github/fairinternal/postman/postman/ \
    && uv pip install --no-build-isolation -e . \
    && N_DIPCC_JOBS=8 make \
    && ./build/selfplay/prioritized_replay_test \
    && python -m pytest -q heyhi/ fairdiplomacy/ parlai_diplomacy/ unit_tests/ \
    && rm -rf build dipcc/build thirdparty/github/fairinternal/postman/cmake_build

# Switch to the build of torch used at run time
RUN uv pip install "torch==1.7.1+${TORCH_BUILD}" "torchvision==0.8.2+${TORCH_BUILD}" -f "$TORCH_INDEX"

# Vocabulary that ParlAI would otherwise download when it loads a language model
RUN dir=/opt/venv/lib/python3.8/site-packages/data/gpt2 \
    && mkdir -p "$dir" && cd "$dir" \
    && curl -fLO https://dl.fbaipublicfiles.com/fairseq/gpt2_bpe/vocab.bpe \
    && curl -fLO https://dl.fbaipublicfiles.com/fairseq/gpt2_bpe/encoder.json \
    && echo "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5  vocab.bpe" | sha256sum -c - \
    && echo "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783  encoder.json" | sha256sum -c -

# Copy the result, so that the final image does not contain intermediate layers
FROM base
COPY --from=build /opt /opt
CMD ["/bin/bash"]

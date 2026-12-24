SHELL := /usr/bin/env bash

FEATURES := crispen-rpc/ocio,crispen-rpc/oiio,crispen-ui/ocio,crispen-ui/oiio

.PHONY: ci-lint ci-build models

# The networks that select objects, judge depth and find faces. The commits fix which files
# are fetched.
MODEL_SOURCE := https://raw.githubusercontent.com/yformer/EfficientSAM/d525f622e6f640acf5a0fc37c7ca1f243da5bde0/weights
DEPTH_SOURCE := https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx
FACE_SOURCE := https://huggingface.co/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx
MODEL_FOLDER := $(or $(CRISPEN_MODELS),$(or $(XDG_DATA_HOME),$(HOME)/.local/share)/crispen/models)

models:
	mkdir -p "$(MODEL_FOLDER)"
	cd "$(MODEL_FOLDER)" && \
	for half in encoder decoder; do \
		curl --fail --location --remote-name "$(MODEL_SOURCE)/efficient_sam_vitt_$$half.onnx" || exit 1; \
	done && \
	curl --fail --location --output depth_anything_v2_small.onnx "$(DEPTH_SOURCE)" && \
	curl --fail --location --remote-name "$(FACE_SOURCE)" && \
	printf '%s  %s\n' \
		afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c depth_anything_v2_small.onnx \
		8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 face_detection_yunet_2023mar.onnx \
		84ed466ffcc5c1f8d08409bc34a23bb364ab2c15e402cb12d4335a42be0e0951 efficient_sam_vitt_encoder.onnx \
		a62f8fa5ea080447c0689418d69e58f1e83e0b7adf9c142e2bd9bcc8045c0b11 efficient_sam_vitt_decoder.onnx \
		| sha256sum --check

# Strict linting of everything (requires system OIIO/OCIO dev packages).
ci-lint:
	cargo clippy --workspace --all-targets --features $(FEATURES) -- -D warnings

# Build and test everything, and the library without a GPU.
ci-build:
	cargo build -p crispen --no-default-features
	cargo build -p crispen-ui --no-default-features
	cargo test --workspace --features $(FEATURES)

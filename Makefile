SHELL := /usr/bin/env bash

FEATURES := crispen-rpc/ocio,crispen-rpc/oiio,crispen-ui/ocio,crispen-ui/oiio

.PHONY: ci-lint ci-build models better-model denoise-model

# The networks that select objects, judge depth and find faces. The commits fix which files
# are fetched.
MODEL_SOURCE := https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/e0218acf80c8609ba2c7e53ef9666927653193fa/onnx
MEMORY_SOURCE := https://huggingface.co/facebook/sam2.1-hiera-small/resolve/ee5bba1d82bb8749febdf90f45e84b687142ba03/model.safetensors
DEPTH_SOURCE := https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx
FACE_SOURCE := https://huggingface.co/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx
MODEL_FOLDER := $(or $(CRISPEN_MODELS),$(or $(XDG_DATA_HOME),$(HOME)/.local/share)/crispen/models)

models:
	mkdir -p "$(MODEL_FOLDER)/sam2.1_small"
	cd "$(MODEL_FOLDER)" && \
	for file in {vision_encoder,prompt_encoder_mask_decoder}.onnx{,_data}; do \
		curl --fail --location --output "sam2.1_small/$$file" "$(MODEL_SOURCE)/$$file" || exit 1; \
	done && \
	curl --fail --location --output sam2.1_small/model.safetensors "$(MEMORY_SOURCE)" && \
	curl --fail --location --output depth_anything_v2_small.onnx "$(DEPTH_SOURCE)" && \
	curl --fail --location --remote-name "$(FACE_SOURCE)" && \
	printf '%s  %s\n' \
		afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c depth_anything_v2_small.onnx \
		8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 face_detection_yunet_2023mar.onnx \
		aacf1f7137bb6fffcf6bf166abcfabe28f57a76059254f3fb611c4a64a208119 sam2.1_small/vision_encoder.onnx \
		260fd1f0a34e72a3dc79a739e563b4facc0ba75504818b433a1f808e66637456 sam2.1_small/vision_encoder.onnx_data \
		079c59b261f723ff5c6a125e69b0170a957b21c58738c28d2b0394ecd0587d7f sam2.1_small/prompt_encoder_mask_decoder.onnx \
		f9e59a584ab8ced21fa812c211bc01084204db1c9e92a5ef4fb3a49972b4e864 sam2.1_small/prompt_encoder_mask_decoder.onnx_data \
		0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60 sam2.1_small/model.safetensors \
		| sha256sum --check

# A larger network that selects objects, which is optional.
BETTER_SOURCE := https://huggingface.co/facebook/sam2.1-hiera-large/resolve/665f8e2ad61cf5f53d65644ff27c8ee525124610/model.safetensors

better-model:
	mkdir -p "$(MODEL_FOLDER)/sam2.1_large"
	cd "$(MODEL_FOLDER)" && \
	curl --fail --location --output sam2.1_large/model.safetensors "$(BETTER_SOURCE)" && \
	printf '%s  %s\n' \
		dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230 sam2.1_large/model.safetensors \
		| sha256sum --check

# The networks for AI noise reduction, which are optional: one for video, and one for stills.
VIDEO_NOISE_SOURCE := https://raw.githubusercontent.com/m-tassano/fastdvdnet/fb9449bd328a57423650fba7d86364e0cda648e2/model.pth
STILL_NOISE_SOURCE := https://huggingface.co/synthscript/drunet-color-onnx/resolve/a2b9fccfa27b197f44a3876c567f5e48970c44a7/drunet_color.onnx

denoise-model:
	mkdir -p "$(MODEL_FOLDER)"
	cd "$(MODEL_FOLDER)" && \
	curl --fail --location --output fastdvdnet.pth "$(VIDEO_NOISE_SOURCE)" && \
	curl --fail --location --remote-name "$(STILL_NOISE_SOURCE)" && \
	printf '%s  %s\n' \
		9d9d8413c33e3d9d961d07c530237befa1197610b9d60602ff42fd77975d2a17 fastdvdnet.pth \
		2ae3ab5eb15daac2ee79be984d584b908ce7f0f60b27be87d005f728c2aa0087 drunet_color.onnx \
		| sha256sum --check

# Strict linting of everything (requires system OIIO/OCIO dev packages).
ci-lint:
	cargo clippy --workspace --all-targets --features $(FEATURES) -- -D warnings

# Build and test everything, and the library without a GPU.
ci-build:
	cargo build -p crispen --no-default-features
	cargo build -p crispen-ui --no-default-features
	cargo test --workspace --features $(FEATURES)

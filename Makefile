SHELL := /usr/bin/env bash

FEATURES := crispen-rpc/ocio,crispen-rpc/oiio,crispen-ui/ocio,crispen-ui/oiio

.PHONY: ci-lint ci-build models better-model denoise-model package

# The networks are described in the README.
models:
	scripts/models.sh basic

better-model:
	scripts/models.sh better

denoise-model:
	scripts/models.sh noise

# Archive and Debian package for this kind of computer, in target/package.
package:
	scripts/package.sh

# Strict linting of everything (requires system OIIO/OCIO dev packages).
ci-lint:
	cargo clippy --workspace --all-targets --features $(FEATURES) -- -D warnings

# Build and test everything, and the library without a GPU.
ci-build:
	cargo build -p crispen --no-default-features
	cargo build -p crispen-ui --no-default-features
	cargo test --workspace --features $(FEATURES)

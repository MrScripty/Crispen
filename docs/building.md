# Building Crispen

## Launcher

Run these from the repository root:

```bash
./launcher.sh                       # Build in release mode and open the application
./launcher.sh --build               # Only build
./launcher.sh --run                 # Only run what was built before
./launcher.sh --debug               # Unoptimized build
./launcher.sh --features ocio,oiio  # With the optional bridges
./launcher.sh -- --rpc shot.mov     # Pass arguments to the application
```

It builds the application `crispen` and the API server `crispen-rpc` into
`target/release`. Both also build with plain `cargo build --release -p crispen-ui`
and `-p crispen-rpc`. Without a GPU backend, add `--no-default-features`.

## Native color libraries

Only the optional bridges `crispen-ocio` and `crispen-oiio` need them. On
Ubuntu/Debian:

```bash
sudo apt install pkg-config libopencolorio-dev libopenimageio-dev
```

The build scripts first check explicit install prefixes, then `pkg-config`, then
local source builds:

```bash
export CRISPEN_OIIO_PREBUILT_DIR=/opt/oiio
export CRISPEN_OCIO_PREBUILT_DIR=/opt/ocio
```

`CRISPEN_OIIO_CMAKE_PREFIX_PATH` and `CRISPEN_OCIO_CMAKE_PREFIX_PATH` help source
builds find their dependencies. `CRISPEN_OIIO_SKIP_NATIVE_BUILD=1` and
`CRISPEN_OCIO_SKIP_NATIVE_BUILD=1` skip the native code for check-only work; the
result does not link.

Prefer the system libraries or a prebuilt prefix in a fresh checkout: the URL of
the OpenColorIO submodule points to a folder on the maintainer's computer.

## Verification

```bash
make ci-lint   # Strict Clippy on the whole workspace
make ci-build  # Build and test everything, and the library without a GPU
```

Set `CRISPEN_BLENDER` to include the test that converts scenes with Blender when it
is not on the `PATH`; without Blender the test is skipped.

The GitHub workflow runs both on Ubuntu with a software Vulkan driver. It does not
open the application's window, and the tests that need neural networks, a
Blackmagic RAW clip or Resolve's tables are not run there.

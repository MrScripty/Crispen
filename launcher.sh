#!/usr/bin/env bash
# Builds and opens Crispen.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

usage() {
    cat <<'TEXT'
Usage: ./launcher.sh [--build | --run] [--debug] [--features LIST] [-- ARGS…]

  --build          Only build
  --run            Only run what was built before
  --debug          Unoptimized build
  --features LIST  Optional bridges: ocio, oiio or ocio,oiio
  -- ARGS          For the application: [--rpc [PORT]] [FILE…]
TEXT
}

build=true run=true profile=release features=()
while (($#)); do
    case $1 in
        --build) run=false ;;
        --run) build=false ;;
        --debug) profile=debug ;;
        --features)
            features=(--features "${2:?--features needs a list}")
            shift
            ;;
        -h | --help)
            usage
            exit
            ;;
        --)
            shift
            break
            ;;
        *)
            usage >&2
            exit 2
            ;;
    esac
    shift
done

if $build; then
    release=()
    [[ $profile == release ]] && release=(--release)
    cargo build "${release[@]}" -p crispen-ui -p crispen-rpc "${features[@]}"
fi
if $run; then
    app=target/$profile/crispen
    [[ -x $app ]] || {
        echo "$app does not exist yet; run ./launcher.sh without --run" >&2
        exit 1
    }
    exec "$app" "$@"
fi

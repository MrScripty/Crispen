#!/usr/bin/env bash
# Downloads the networks that Crispen uses and checks them. The addresses name exact
# versions, and only the expected files are kept.
set -euo pipefail

usage() {
    cat <<'TEXT'
Usage: crispen-models [basic] [better] [noise]

  basic    Select and follow objects, judge depth, find faces (470 MB); the default
  better   Select objects with a larger network (900 MB)
  noise    AI noise reduction (140 MB)

They go to $CRISPEN_MODELS, or else ~/.local/share/crispen/models.
TEXT
}

hugging=https://huggingface.co
small=$hugging/onnx-community/sam2.1-hiera-small-ONNX/resolve/e0218acf80c8609ba2c7e53ef9666927653193fa/onnx
folder=${CRISPEN_MODELS:-${XDG_DATA_HOME:-$HOME/.local/share}/crispen/models}

# fetch SHA256 FILE ADDRESS
fetch() {
    local sum=$1 file=$folder/$2 from=$3
    if [[ -f $file ]] && sha256sum --status --check <<<"$sum  $file"; then
        echo "$2 is there"
        return
    fi
    mkdir -p "$(dirname "$file")"
    curl --fail --location --output "$file.part" "$from"
    if ! sha256sum --status --check <<<"$sum  $file.part"; then
        rm -f "$file.part"
        echo "$from is not the expected file" >&2
        exit 1
    fi
    mv "$file.part" "$file"
    echo "$2 is ready"
}

basic() {
    fetch aacf1f7137bb6fffcf6bf166abcfabe28f57a76059254f3fb611c4a64a208119 \
        sam2.1_small/vision_encoder.onnx $small/vision_encoder.onnx
    fetch 260fd1f0a34e72a3dc79a739e563b4facc0ba75504818b433a1f808e66637456 \
        sam2.1_small/vision_encoder.onnx_data $small/vision_encoder.onnx_data
    fetch 079c59b261f723ff5c6a125e69b0170a957b21c58738c28d2b0394ecd0587d7f \
        sam2.1_small/prompt_encoder_mask_decoder.onnx $small/prompt_encoder_mask_decoder.onnx
    fetch f9e59a584ab8ced21fa812c211bc01084204db1c9e92a5ef4fb3a49972b4e864 \
        sam2.1_small/prompt_encoder_mask_decoder.onnx_data \
        $small/prompt_encoder_mask_decoder.onnx_data
    fetch 0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60 \
        sam2.1_small/model.safetensors \
        $hugging/facebook/sam2.1-hiera-small/resolve/ee5bba1d82bb8749febdf90f45e84b687142ba03/model.safetensors
    fetch afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c \
        depth_anything_v2_small.onnx \
        $hugging/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx
    fetch 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 \
        face_detection_yunet_2023mar.onnx \
        $hugging/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx
}

better() {
    fetch dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230 \
        sam2.1_large/model.safetensors \
        $hugging/facebook/sam2.1-hiera-large/resolve/665f8e2ad61cf5f53d65644ff27c8ee525124610/model.safetensors
}

# One for video, and one for stills.
noise() {
    fetch 9d9d8413c33e3d9d961d07c530237befa1197610b9d60602ff42fd77975d2a17 \
        fastdvdnet.pth \
        https://raw.githubusercontent.com/m-tassano/fastdvdnet/fb9449bd328a57423650fba7d86364e0cda648e2/model.pth
    fetch 2ae3ab5eb15daac2ee79be984d584b908ce7f0f60b27be87d005f728c2aa0087 \
        drunet_color.onnx \
        $hugging/synthscript/drunet-color-onnx/resolve/a2b9fccfa27b197f44a3876c567f5e48970c44a7/drunet_color.onnx
}

(($#)) || set -- basic
for set in "$@"; do
    case $set in
        basic | better | noise) ;;
        -h | --help)
            usage
            exit
            ;;
        *)
            usage >&2
            exit 2
            ;;
    esac
done
for set in "$@"; do "$set"; done

#!/usr/bin/env bash
# Publishes the cutout model as a GitHub release, where beaker downloads it.
#
#   uv run cutout_model/export_birefnet.py --size 768 --out birefnet-lite-768.onnx
#   cutout_model/upload_cutout.sh birefnet-lite-768.onnx
set -euo pipefail

TAG="beaker-cutout-model-v2"
MODEL="${1:?the model file is missing}"
MD5="92fe7068f5719f9ebe40bffe06322602" # as in beaker/src/models.rs

echo "$MD5  $MODEL" | md5sum --check

folder="$(mktemp -d)"
trap 'rm -rf "$folder"' EXIT
curl --fail --silent --show-error --location --output "$folder/LICENSE.md" \
  https://raw.githubusercontent.com/ZhengPeng7/BiRefNet/main/LICENSE

git tag --annotate "$TAG" --message "$TAG"
git push origin "$TAG"
# Not "latest": that is the newest beaker, not the newest model
gh release create "$TAG" --verify-tag --latest=false --title "$TAG" --notes "\
BiRefNet_lite for \`beaker cutout\`, at 768 x 768 pixels, thanks to https://github.com/ZhengPeng7/BiRefNet. \
Available under the MIT license. Made with \`cutout_model/export_birefnet.py\`." \
  "$MODEL" "$folder/LICENSE.md"

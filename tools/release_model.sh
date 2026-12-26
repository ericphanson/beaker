#!/usr/bin/env bash
# Publishes a model as a GitHub release, where beaker downloads it.
#
#   tools/release_model.sh TAG NOTES.md MODEL.onnx [MORE FILES, such as its licence]
#
# Enter the model in beaker/src/models.rs first: the script checks its address, size and MD5.
set -euo pipefail
cd "$(dirname "$0")/.."

tag="${1:?the tag is missing}" notes="${2:?the file with the notes is missing}" model="${3:?the model is missing}"
url="https://github.com/ericphanson/beaker/releases/download/$tag/$(basename "$model")"
md5="$(md5sum "$model" | cut -d' ' -f1)"
bytes="$(stat -c %s "$model" | sed -E ':a;s/^([0-9]+)([0-9]{3})/\1_\2/;ta')"
for fact in "$url" "$md5" "$bytes"; do
  grep -qF "$fact" beaker/src/models.rs || { echo "models.rs does not mention $fact" >&2; exit 1; }
done

git tag --annotate "$tag" --message "$tag"
git push origin "$tag"
# Not "latest": that is the newest beaker, not the newest model
gh release create "$tag" --verify-tag --latest=false --title "$tag" --notes-file "$notes" "${@:3}"
echo "Now run the end-to-end tests with an empty ONNX_MODEL_CACHE_DIR."

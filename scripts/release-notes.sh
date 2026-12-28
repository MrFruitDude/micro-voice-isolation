#!/usr/bin/env bash
# Print the changelog section for a tag: release-notes.sh asm-v0.1.0
# Fails unless the file VERSION has the same version and the changelog has dated notes for it.
set -euo pipefail
cd "$(dirname "$0")/.."
tag="$1"
current="asm-v$(cat VERSION)"
[ "$tag" = "$current" ] || { echo "tag $tag, but VERSION says $current" >&2; exit 1; }
grep -qE "^## $tag \([0-9]{4}-[0-9]{2}-[0-9]{2}\)$" CHANGELOG.md || { echo "CHANGELOG.md has no dated section for $tag" >&2; exit 1; }
notes="$(awk -v t="$tag" '/^## /{on = ($2 == t); next} on' CHANGELOG.md)"
[ -n "${notes//[[:space:]]/}" ] || { echo "CHANGELOG.md has no notes for $tag" >&2; exit 1; }
printf '%s\n' "$notes"

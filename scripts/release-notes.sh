#!/usr/bin/env bash
# Print the changelog section for a tag: release-notes.sh v0.1.0
# Fails unless the file VERSION has the same version and the changelog has notes for it.
set -euo pipefail
cd "$(dirname "$0")/.."
version="${1#v}"
current="$(cat VERSION)"
[ "$1" = "v$current" ] || { echo "tag $1, but VERSION says $current" >&2; exit 1; }
notes="$(awk -v v="$version" '/^## /{on = ($2 == v); next} on' CHANGELOG.md)"
[ -n "${notes//[[:space:]]/}" ] || { echo "CHANGELOG.md has no notes for $version" >&2; exit 1; }
printf '%s\n' "$notes"

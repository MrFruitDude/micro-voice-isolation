#!/usr/bin/env bash
# Print the changelog section for a tag: release-notes.sh v0.1.0
# Fails unless Cargo.toml has the same version and the changelog has notes for it.
set -euo pipefail
cd "$(dirname "$0")/.."
version="${1#v}"
cargo="$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)"
[ "$1" = "v$cargo" ] || { echo "tag $1, but Cargo.toml says $cargo" >&2; exit 1; }
notes="$(awk -v v="$version" '/^## /{on = ($2 == v); next} on' CHANGELOG.md)"
[ -n "${notes//[[:space:]]/}" ] || { echo "CHANGELOG.md has no notes for $version" >&2; exit 1; }
printf '%s\n' "$notes"

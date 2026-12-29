# Releasing the assembly version

The assembly version lives on the branch `assembly` and has its own releases, numbers and tags (`asm-v0.1.0`). The Rust version stays on `main` with its `v0.2.0` tags and its own workflows. Neither can start the other's release, and GitHub's "Latest" stays with the Rust version. Do not merge this branch into `main`: that would remove the Rust version.

1. Set the new version in `VERSION`.
2. Add a `## asm-vX.Y.Z (YYYY-MM-DD)` section to `CHANGELOG.md`. It becomes the release text.
3. Commit, push to `assembly` and wait for CI to pass.
4. `git tag asm-vX.Y.Z && git push origin asm-vX.Y.Z`

The [release workflow](.github/workflows/assembly-release.yml) checks the tag against the branch, `VERSION` and the changelog, runs every test on all five systems, packages the same files that were tested, then publishes them with checksums and a signed record of where they were built. If any step fails, nothing is published.

**New weights:** replace the files in `weights/`, their checkpoints, the scores in the README and `results/`, and the expected output in `tests/data/`. The test in `tests/test_micro.py` fails until the filter's output matches the version that was scored.

For the optional 4-bit variants, the `.mlb` files are the compact checkpoints. Keep each beside its expanded `.nfw` under the same name. Record the SHA-256 of the scored program's output on `tests/data/call.pcm` at 16 kHz in `tests/data/int4.sha256`. CI checks both converters against the expanded files and each platform against those output hashes. The model-only ZIP includes all six pairs, the unpacker and the meeting results.

**Check a download:**

```sh
sha256sum --check --ignore-missing SHA256SUMS
gh attestation verify FILE --repo MrFruitDude/micro-voice-isolation
```

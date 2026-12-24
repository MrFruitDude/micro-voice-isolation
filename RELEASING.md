# Releasing

1. Set the new version in `Cargo.toml` and run `cargo check`, which updates `Cargo.lock`.
2. Add a `## X.Y.Z (date)` section to `CHANGELOG.md`. It becomes the release text.
3. Commit, push to `main` and wait for CI to pass.
4. `git tag vX.Y.Z && git push origin vX.Y.Z`

The [release workflow](.github/workflows/release.yml) checks that the tag, version and changelog agree, runs every test, builds and tests five downloads, then publishes them with checksums and a signed record of where they were built. If any step fails, nothing is published.

**New weights:** replace the files in `weights/`, their checkpoints, the scores in the README and `results/`, and the expected output in `tests/data/`. The test in `tests/scored.rs` fails until the filter's output matches the version that was scored.

**Check a download:**

```sh
sha256sum --check --ignore-missing SHA256SUMS
gh attestation verify FILE --repo MrFruitDude/micro-voice-isolation
```

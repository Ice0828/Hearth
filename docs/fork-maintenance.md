# Fork maintenance

This is a personal fork of [Sal7one/Hearth](https://github.com/Sal7one/Hearth) carrying
the owner's own changes. It exists to produce installable Android builds for the owner's
own device, not to be a distribution channel.

Two things distinguish it from upstream, and both are deliberate:

- **Android arm64 only.** Upstream builds four ABIs across two flavors. This fork builds
  `arm64-v8a` in the `play` flavor and nothing else.
- **Upstream merges are manual.** The watcher reports new upstream releases; it never
  merges, rebases or builds on their behalf.

## Workflow inventory

| Workflow | Trigger | Purpose |
|---|---|---|
| `upstream-release.yml` | Daily 04:23 UTC, manual | Reports a new upstream release as an issue. Never merges. |
| `build-android.yml` | Push to `personal`, `v*` tag push, manual | Builds and verifies the arm64 `play` QA APK; a `v*` tag push also publishes it as a GitHub Release. |
| `native-host.yml` | Push touching C++, manual | Host-side native test suites, including the speech expansion tests. |

Upstream's `android.yml`, `desktop.yml` and `native-abi-smoke.yml` were removed. The
first is replaced by `build-android.yml` at the narrower scope above; the other two
build desktop installers and a four-ABI emulator matrix that this fork does not ship.

`publish-existing.yml` was also removed. It republished any earlier run's artifact
under an arbitrary tag with `--clobber`, which could attach an APK that the build's
verification step never passed. With a `v*` tag push driving the release, the
recovery path is to re-run the workflow, so that bypass is gone.

## Taking an upstream release

1. The watcher opens an issue when upstream publishes a tag the fork has not reported.
   `.github/upstream-release.txt` holds the last reported tag; the workflow advances it
   after opening the issue, so the same release is never reported twice.
2. Fetch and merge upstream into your working branch yourself, and resolve conflicts.
   Expect conflicts in the files this fork changes: the speech model catalog, the
   caption engine list, the translation protocol and their string resources.
3. If the merge touched `common-jni/src/main/cpp/**` or moved the transcribe.cpp pin,
   rebuild the native speech runtime before building an APK (next section).
4. Run the Android arm64 build workflow, or build locally.

## Building

```
./gradlew -PhearthAbis=arm64-v8a test :app:compilePlayQaKotlin :app:assemblePlayQa
python3 scripts/verify-release.py --abis arm64-v8a --flavors play
```

The QA variant is debug-signed. It is installable on the owner's device and is not a
signed release; `verify-release.py` treats it as an internal check, not delivery.

`--abis` and `--flavors` narrow `verify-release.py` to what was actually built. Without
them the script expects all four ABIs and both flavors, which this fork does not produce.
The runtime manifests still have to *cover* the requested ABIs — narrowing says which
ones to check, not that the others may be missing.

Gradle writes a `universal` APK even when `--abis` names one ABI, but with a single ABI
there is nothing to split, so it is a byte-identical duplicate of the filtered APK. The
script skips it in that case; with several ABIs the universal build carries every library
and is checked on its own. The build workflow uploads the filtered APK by name for the
same reason — globbing `*.apk` would ship two copies of the same file.

## Native runtime rebuild

`verify-release.py` checks committed native libraries against the source snapshots and
pins recorded in their `runtime-build.json` manifests. Changing C++ under
`common-jni/src/main/cpp/`, or moving the transcribe.cpp revision in
`common-jni/src/main/cpp/speech/expansion/versions.h`, invalidates those hashes and the
check fails until the runtime is rebuilt:

```
bash scripts/speech/build-expansion-runtimes.sh
python3 scripts/speech/stage-expansion-runtimes.py
```

The expansion runtime is arm64-only by construction, so this step does not grow with the
ABI question above.

## Releasing from CI

Releases are built and published by GitHub Actions. There is no local build step and
no manual APK upload. Pushing a `v*` tag is the trigger. On this fork
`workflow_dispatch` currently answers HTTP 422 ("Actions has been disabled for this
repository"), so the tag push is the reliable path; the dispatch input stays for the
day it works again.

1. Edit `RELEASE_NOTES.md`. It is the cumulative changelog and becomes the release
   body verbatim (`gh release create --notes-file RELEASE_NOTES.md`).
2. Raise `versionCode` in `app/build.gradle.kts` (and `versionName` where it applies).
3. Commit and push to `personal`.
4. Tag the release commit and push the tag:

   ```sh
   git tag v0.30.5-fork.2
   git push origin v0.30.5-fork.2
   ```

   Creating the same tag from GitHub's **Releases → Draft a new release** page works
   too; the workflow creates the release itself, so a bare tag is enough.
5. `build-android.yml` starts on the tag. It builds the arm64 `play` QA APK, runs
   `python3 scripts/verify-release.py --abis arm64-v8a --flavors play`, and the
   `publish` job attaches `app-play-arm64-v8a-qa.apk` to a release for that
   tag, titled `Hearth <tag> (fork, arm64)`.

The publish step is idempotent. If a release for the tag already exists — a re-run,
or a draft created by hand — the job uploads the APK with `gh release upload
--clobber` instead of failing. On a tag push the tag already exists, so
`gh release create` is never given `--target`.

### When a release fails

- **Build failed:** nothing is published and the previous release is untouched. Fix
  the commit, then either push a new commit and tag, or — while the tag has no
  release yet — delete and recreate the tag (`git push origin :v0.30.5-fork.2` then
  push it again). Prefer a new tag once a release exists: moving a published tag
  invalidates the tag-to-commit record the release points at.
- **Only `publish` failed:** open the run and use **Re-run failed jobs**. The
  successful build job's artifact is reused, and the existing-release branch of the
  script replaces the asset. There is no "republish another run's APK" workflow
  anymore; that path could ship an unverified artifact.
- Look at the `publish` job log for the `gh release view`/`create`/`upload` output
  and the final `Release URL:` line. A permissions error there means the job lost
  `contents: write`; the `build` job is intentionally read-only and must not be
  promoted to fix it.

`workflow_dispatch` can still publish in the same way by supplying `release_tag`
(a tag that may not exist yet); the workflow then creates the tag as part of
`gh release create`.

## What this fork adds over upstream

- **Cohere Transcribe 2.0 nano** — a 456M GGUF in the `cohere_v2` family, 14 languages,
  Apache-2.0. ARM64 only, like the other transcribe.cpp backends.
- **Keyless translation providers** — free Google and Microsoft endpoints that need no
  API key. They are undocumented public endpoints with no stability guarantee; see
  [conversation cloud translation](conversation-cloud-translation.md) for the caveats.
# Complete-source release preparation

Maintain one complete source tree under Apache-2.0. No private modules, mixed
excerpts or native-compilation pipeline. Snapshots exclude sensitive/local files,
not product implementations. Source bytes and runtime identities remain unchanged.

1. Run `python release/source.py export DESTINATION` with a new empty directory
   outside the working tree. Review source-manifest.json and sensitive findings.
   Full backend/frontend/Agent/security source, deployment and tests are included.
   History, downloaded datasets/weights, credentials and local config are excluded.
   Case-specific historical probes and internal audit documents are not source inputs.
2. Run `python release/generate_compose.py` before exporting when wiring changes.
   Run `python release/build.py DESTINATION LOG_DIRECTORY` to build local images.
   The standard Dockerfiles build control/web/models/egress/science from the same
   complete snapshot. `--only` permits necessary retries; nothing is pushed.
3. Run relevant existing tests and clean deployment acceptance using new volumes.
   Test Linux amd64 and Windows Docker Desktop Linux containers separately.
   Include initialization, model/retrieval, MCP, Python/R/Bash, dependency reuse,
   controlled network access, stop/recovery, persistence and necessary migrations.
   Keep existing source digests, environment identities and approval rules intact.
4. Inspect every final image layer with `image_audit.py`. Generate actual image
   SBOMs and third-party/license inventories; preserve notices and required license
   texts/source availability. Missing SBOM tooling is missing evidence, not success.
   Review docs/product/licenses.md, especially collected third-party protocols.
5. Run `python release/create_manifest.py create MANIFEST.json --source-directory
   DESTINATION`. Fill verified RepoDigests, image SBOM hashes, scientific inventory,
   model revisions/hashes, source revision and platform results. All use the product
   version in pyproject.toml. Source snapshots are generated artifacts, not a fork.
   `validate` rejects incomplete evidence and pending publication authorization.
6. Resolve GHCR organization/image placeholders, then obtain the owner's explicit
   final approval before creating/pushing GitHub or publishing GHCR images.

Current non-Git trees use a source-tree digest and `source_commit: null`, never a
fabricated commit. A release from a Git checkout should record the actual revision.
Contributions go to the same full tree. Apache-2.0 covers project source; third-party
components retain their licenses. There is no private product license to approve.

Do not use `docker compose down -v` as a stop command. Never initialize or migrate
historical developer data while testing delivery. Real biological task acceptance
and any public analysis case require the owner's separate instruction.

# Persistence and upgrades

The runtime volume retains accounts/model configuration, website keys, files,
execution receipts/checkpoints, environment material/cache metadata and model
weights. MySQL, Redis AOF, Qdrant storage and snapshots have separate named volumes.
Derived science images are in the Docker daemon image store, not in a Compose volume.

Use `docker compose stop` for a normal stop. Never use `down -v` as a stop/restart
instruction. First stop accepting work and settle active executions using existing
RunControl and receipt reconciliation. Guard must retain deadline-cleanup access.

Before upgrading, record all image digests and back up SQL, the website SQLite
database and both matching website keys, files, execution/environment records and
vector snapshots. Losing `website-model-secret.key` cannot be repaired by generating
a new key for existing encrypted credentials.

Run the existing explicit `upgrade-db` maintenance command against the intended
installation only. Schema checks/fingerprints and approval guards are retained.
New source currently declares schema version 8. Test upgrades on an isolated copy;
do not migrate a developer's existing historical installation during packaging work.
After migration, an old image alone is not a guaranteed rollback: restore the
matching old data backup and configuration as required by the migration.

Verification must cover account/model persistence, task/Memory ownership, vectors,
environment reuse and safe stop/recovery. This preview has not passed platform or
real container migration acceptance.

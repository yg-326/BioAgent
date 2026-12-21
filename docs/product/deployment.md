# Deployment preparation

First release target: Linux/amd64, including Linux containers on Windows Docker
Desktop. CPU BGE-M3 and Reranker use the existing single inference service.
ARM64/GPU are not validated. The planned verification baseline is Engine 28+
and Compose 2.35+. Engine 28 is needed for the existing isolated public-download
bridge; Compose gateway priorities require 2.33.1+. The chosen baseline has not
yet passed actual Windows or Linux deployment acceptance.

The files and image names in this candidate are not a ready release. Do not point
them at an existing installation. No historical database is migrated automatically.

Complete source is Apache-2.0, with independent third-party licenses. Build all
images locally using `release/build.py` from a complete sanitized source snapshot,
or use reviewed prebuilt image references. There is no private code/compilation
dependency. End users of released images do not need Python/Node/R installed.

After verified images become available, the new-install flow is:

1. Copy `deploy/product.env.example` and set the reviewed image references.
2. Create a new dedicated `bioagent-data` Docker volume. Inspect its `Mountpoint`;
   set `BIOAGENT_RUNTIME_ROOT` to that exact daemon path. The trusted control
   containers mount this volume at the same path, so the existing compute and
   package-build bind mounts continue to refer to the same bytes on both platforms.
3. Run `/app/deploy/product_admin.py prepare` from the trusted control image as
   root, mounting that new volume at the configured path and the install directory
   at `/install`. It reuses the exclusive existing preparation helper, generates
   distinct secrets, writes `deployment.env`, and never prints secrets. Review
   permissions on Windows because POSIX modes alone do not configure Windows ACLs.
   The `/install` directory must already exist and have no `deployment.env`.
   Preparation assigns the new runtime root and its private environment file to
   `BIOAGENT_UID`/`BIOAGENT_GID`; the exported file uses the install directory's
   owner. Subsequent maintenance uses the same configured application identity.
4. Pull the reviewed science image, then run `configure-science --science-image
   IMAGE@sha256:DIGEST` in that control image with `--user 0:0`, like prepare.
   Egress configuration also requires this trusted maintenance identity: its
   master authentication file remains root-only. API/worker/Guard remain non-root.
   The helper uses the existing real
   Python/R/Bash probes to create template facts; it does not run an analysis or
   invent image/package hashes. An already-configured environment is not overwritten.
5. Provision the exact BGE/Reranker weights under the volume's `weights/bge-m3`
   and `weights/reranker`. Record revisions, hashes and licenses. Startup is offline;
   missing weights are not silently downloaded.
6. Using the generated environment file, start MySQL/Redis/Qdrant, provision the
   existing database roles, and run the existing maintenance `init` service. It
   initializes core/background/Memory and website storage and keys. Start the
   remaining services with `docker compose up -d`.
7. Open `http://localhost:8080`, create the first local account, then configure
   model credentials. Email is only a login identifier; no email delivery occurs.
   Registration closes after the first account, under the same SQLite writer lock.

Use the existing `deploy/mysql/roles.sh` role provisioning step before API/worker
startup. The explicit `init` maintenance profile uses the database administrator
to install the original SQL safety triggers under MySQL binary logging. API and
worker retain distinct DML-only roles; neither receives SUPER privileges. Do not
substitute root credentials in normal services or relax global trust flags.

Default gateway binding is `127.0.0.1`. For remote servers, set exact website Hosts
and HTTPS Origin, keep source checks enabled, and add `deploy/compose.product-https.yml`
with an explicit `BIOAGENT_TLS_ROOT`. It reuses nginx and the existing letsencrypt
directory layout (`live/DOMAIN/fullchain.pem` and `privkey.pem`). Set the public HTTPS
port/Origin consistently. An existing TLS reverse proxy is also an option; an extra
service is not required. Complete bootstrap locally before exposing an installation.
Remote HTTP origins are rejected. No Vite development server is shipped.
Hosts are persisted in the new installation's `website-settings.json`. When
changing an existing deployment's public address, explicitly update that reviewed
settings file together with Origin and gateway configuration; initialization never
silently overwrites it or an existing account database.

The deployment must pass actual volume round-trip, Guard, scientific inventory,
and clean-start checks before it can be described as supported. Static Compose
parsing alone is not deployment acceptance.

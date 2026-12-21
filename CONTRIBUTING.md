# Contributing

Maintain one complete source tree. Submit changes to backend, frontend, Agent,
execution/security contracts, deployment or tests in this same repository.
Contributions are offered under Apache-2.0; retain upstream attribution and mark
modifications to third-party work. Do not submit user data, credentials, histories,
downloaded datasets or model weights. Use synthetic fixtures for regression tests.

Run tests relevant to the change. Changes to execution authorization, environment
identity, source digests or recovery require evidence for existing contracts;
source openness is not a reason to relax any safety check. Never migrate an
existing installation as part of a build. See release/RELEASING.md for local
snapshot, image build, sensitive-material review and final release evidence.

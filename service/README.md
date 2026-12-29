# autofold owner-local native service

Actual API on the existing native engine. bounded text classification with a declared internal holdout accuracy floor; input order first 75% training and last 25% held, then actual AutoUnit refits all witnesses. 2..8 labels,16..256 unique witnesses, each fit class >=2 and held class >=1. Candidate model_probability or deopt, advisory only; no guarantee of unseen accuracy. Main has previously known novel/paraphrase quality failures; this adapter does not promote those as authorization or claim corrective branch merged.

The owner supplies its own labelled data at startup; no pre-trained artifact or private data is shipped. No arbitrary serialized model upload, public training endpoint, external provider, tools, automatic action, policy authorization or paid metering. The native inference result is advisory. Request payload is not retained; the model exists only in process; changing source data requires deliberate restart and creates a new SHA-256 provenance identifier. SHA is input identity, not proof of training quality.

## Build and install on Linux

From this exact owner source, with the engine's pinned repositories readable:
```bash
cd service
cargo generate-lockfile
cargo build --locked --release
cargo test --locked
```
The standalone service lock is not committed in this checkpoint. Resolve and record it before releasing; the existing root engine lock is unchanged. The native adapter was compiled directly against the previously qualified exact owner engine and transport artifacts, not a fresh Cargo package release build.

## Configure and run

Provide an owner-managed JSON dataset file following the schema below. Keep it private; public source has only synthetic test values. Generate a distinct 64-lowercase-hex-character random operator bearer using your own secret manager and store the exact 64 bytes (no newline) in a mode-0600 file. Never place secrets in source or shell history. Set absolute paths:
```bash
export WEBFOLD_SERVICE_TOKEN_FILE=/run/secrets/autofold-token
export WEBFOLD_SERVICE_MODEL_FILE=/run/private/autofold-training.json
export WEBFOLD_SERVICE_LISTEN=127.0.0.1:8787
./target/release/autofold-api
```
The process fits the operator dataset once before binding. Missing/malformed data or secret prevents startup. /health confirms configured native service, /contract.json describes the exact API. To invoke /v1/decide, use an HTTP client with the existing operator bearer and application/json; inject the bearer privately through your client, not command-line history. Responses contain advisory_only=true and exact operator_data_sha256.

Example public synthetic input (not release weights, not real records):
```json
{"labels":["garden","music"],"witnesses":[{"text":"garden flower soil seed","class":0},{"text":"music melody piano chord","class":1},{"text":"garden flower soil water","class":0},{"text":"music melody piano note","class":1},{"text":"garden flower soil pot","class":0},{"text":"music melody piano rhythm","class":1},{"text":"garden flower soil leaf","class":0},{"text":"music melody piano sound","class":1},{"text":"garden flower soil vine","class":0},{"text":"music melody piano tune","class":1},{"text":"garden flower soil roots","class":0},{"text":"music melody piano song","class":1},{"text":"garden flower soil bloom","class":0},{"text":"music melody piano keys","class":1},{"text":"garden flower soil grow","class":0},{"text":"music melody piano tones","class":1}],"min_holdout_accuracy":0.5}
```
Query:
```json
{"text":"garden flower soil seed"}
```

Use the authenticated POST /v1/decide. The body limit is 64 KiB and 5s read timeout; one CPU slot, no fitting on request, no request logs, duplicate Authorization refused, browser Origin refused, no CORS. Startup file max1MiB. Auth is the independent operator's bearer, *not* a hosted Webfold API key or tenant registry. Do not share tokens between independent deployments.

## Docker / Kubernetes / Cloudflare

After the exact release binary is qualified, build your own nonroot image using it, not an unrelated upstream image. Mount the token and dataset separately as read-only operator secrets; never bake them into layers. Explicit WEBFOLD_SERVICE_PRIVATE_NETWORK=1 and WEBFOLD_SERVICE_LISTEN=0.0.0.0:8787 only for private container network. Map host loopback or use a private ClusterIP service with NetworkPolicy restricting authorized caller pods; TLS termination and no external ingress. Do not allocate public resources before review. No egress needed for this engine. One replica simplest; every replica must verify identical data hash/config and fit before readiness. Docker/Kubernetes deployment is unexecuted here.

Cloudflare can proxy a fixed private native origin after owner auth+TLS qualification; this Rust native host was not built to WASM and no public Worker route is supplied. A pure inference component may later use a separately qualified Worker model representation; do not run fitting in untrusted request paths.

## Qualification

Exact engine commit 7ddad68a6bb7c65f83aeb5938ed8cd24412a1720; native Rust adapter compiled using cached owner engine and Apeiron v0.2.0 e98d525, Axum0.8.9/Tokio1.55 and subtle2.6.1. Two native tests passed (real fit/inference and actual Axum route: missing/incorrect/duplicate bearer, invalid input, exact serialized native result and dataset provenance). Actual loopback TCP HTTP integration passed with synthetic owner data and token; native endpoint returned authenticated input-derived output and rejected missing/duplicate credentials. No external weights, paid services or real credentials, no deployment/release. Root engine quality/evaluation is not implied by this transport test. Fresh standalone locked Cargo package build remains a release gate.

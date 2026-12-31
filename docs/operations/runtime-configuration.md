# Runtime configuration

Backfield services are configured through environment variables. Keep connection strings and secrets
out of images, use the same shared values on every service that participates in a contract, and
distinguish pooled runtime database traffic from direct administrative traffic.

This document describes configuration for local Compose and for systems that consume published
artifacts. **Production self-hosting from this checkout is unsupported**; first administrators are
provisioned with `backfield seed` / `backfield init`, not environment-variable admin bootstrap.

Day-to-day operators usually need only the **Required** section. Everything under **Advanced** has
working code defaults—override when diagnosing capacity, rate limits, or soft-timeouts.

## Required

### Service identity and routing

- `BACKFIELD_CLIENT`: trusted deployment slug used as the EMF `Client` dimension. Required when
  application metrics are enabled; see [`observability.md`](observability.md).
- `BACKFIELD_ENV`: deployment label on structured log lines; defaults to `development`. Core API
  also uses `BACKFIELD_ENV=production` to apply production cookie behavior. Unset, blank, or
  `development` is **development mode**; every other label (`production`, `staging`, `test`, …) is a
  deployment. Outside development mode, the APIs and the worker refuse to start without their
  secrets or with a public development value (see
  [Authentication and encryption](#authentication-and-encryption)). Set it in every deployment.
- `BACKFIELD_HTTP_PATH_PREFIX`: optional prefix stripped before API routing, such as `/api/agate`
  or `/api/stylebook`.
- `APP_VERSION`, `GIT_SHA`, `BUILD_TIME`: build identity returned by API `/version` and emitted at
  worker startup.
- `UI_ORIGIN` / `UI_ORIGINS`: allowed browser origins for API access.
- `PLAYGROUND_ORIGIN`: exact Playground origin allowed by Core and Stylebook API CORS for that
  deployment (for example `https://playground.{organization-slug}.backfield.news`). Local Compose
  already allows `http://localhost:5176` through `UI_ORIGINS` / localhost defaults.
- `PLAYGROUND_ORIGIN_REGEX`: optional CORS origin regex. Defaults to empty; leave unset in
  production and prefer an exact `PLAYGROUND_ORIGIN` per tenant deployment.

All APIs and the worker emit JSON lines to stderr. API request logs exclude health/version paths and
carry shared context such as service, environment, request ID, client, run ID, and job ID. Celery
tasks emit task start/end events.

Health endpoints are `GET /health` on Agate API, Stylebook API, and Core API.

Frontend cross-app destinations are build-time Vite settings. `VITE_AGATE_UI_ORIGIN` and
`VITE_STYLEBOOK_UI_ORIGIN` override tenant sibling-app discovery, `VITE_HELP_URL` overrides the Help
destination (default `https://docs.backfield.news`), and `VITE_PLAYGROUND_URL` overrides the hosted
API Playground destination. Local Agate and Stylebook builds otherwise link to
`http://localhost:5176`; production builds derive
`https://playground.{organization-slug}.backfield.news`. A custom `VITE_PLAYGROUND_URL` may contain
the literal `{organization_slug}` placeholder or identify a fixed tenant deployment.

### Database

- `BACKFIELD_DATABASE_URL`: application database connection string.
- `BACKFIELD_DATABASE_URL_DIRECT`: direct PostgreSQL connection for migrations and administrative
  commands. Migration tooling prefers this value when present.
- `BACKFIELD_ALEMBIC_ROOT`: directory containing `alembic.ini` and `alembic/`; the Agate API
  production image sets it.

Local Compose routes runtime traffic through PgBouncer in transaction mode and sends migration
traffic directly to PostgreSQL.

### Authentication and encryption

- `MASTER_ENCRYPTION_KEY`: one Fernet key shared by Agate API, Core API, Stylebook API, and worker.
  It protects project and organization integration secrets.
- `SESSION_SECRET`: **required** signing key shared by every service that verifies the session
  cookie. There is no built-in application default; unset or empty values fail when creating or
  verifying session tokens (not at package import). `backfield init` generates a value into
  `.env`.
- `SESSION_COOKIE_DOMAIN`: **optional**. When unset or blank, Core API omits the cookie `Domain`
  attribute (host-only cookies). Set it only when sibling hosts must share a session (for example
  a production cookie domain consumed by a separate deployment system). The tenant Playground
  requires a shared parent domain such as `.backfield.news` so its requests to the tenant Core and
  Stylebook APIs include the signed-in session.
- `SERVICE_API_TOKEN`: Bearer token for service-to-service access (comma-separated for multiple).

Local Compose loads public development values for these three keys from `infra/development.env`,
then the root `.env`, so a value in the root `.env` always wins. The development values are in the
repository and protect nothing. Compose sets none of the three keys under `environment:`, so the
root `.env` value reaches the containers with or without `--env-file`; a value exported only in your
shell does not (`backfield up` warns when a shell value differs from the value the containers get;
a direct `docker compose` command does not warn). To change or rotate one of these keys, edit the
root `.env` and recreate the services (`docker compose … up -d --force-recreate`); `restart` keeps
the old values.

Startup check outside development mode (`BACKFIELD_ENV` set to anything but `development`):

- Agate API, Core API, and Stylebook API need all three keys. The worker needs
  `MASTER_ENCRYPTION_KEY` and `SERVICE_API_TOKEN`.
- A service stops at startup when a key it needs is unset or blank, or when any of the three keys
  has a public development value from `infra/development.env` (for `SERVICE_API_TOKEN`, any token in
  the list). The error names each key and never prints a value.
- In local Compose, a key missing from the root `.env` falls back to the development value, so the
  error then says the key has the public development value. Put a private value in the root `.env`.
- Run the same check by hand with `python -m backfield_auth.deployment_secrets <service>`.

An empty environment value is not equivalent to an unset value: a blank line in the root `.env`
overrides the development value with an unusable secret.

### Redis and Celery (core)

- `REDIS_URL`: Celery broker/backend for Agate enqueueing, worker execution, Core public run
  triggers, public API rate limiting, and asynchronous Stylebook jobs.
- `CELERY_QUEUE`: queue name; defaults to `agate`.
- `CELERY_WORKER_CONCURRENCY`: prefork child count; defaults to 16 in the worker image.

The worker app name is `agate_worker`. Queue task families include whole-run and per-item execution,
S3 batch setup/finalization and reviewed-output synchronization, Stylebook bundle transfer, semantic
reindexing, and Stylebook reviews.

### Credentials (Settings first)

Configure AI credentials through **Settings → AI models** and platform credentials through
**Settings → Integrations**. Project overrides take precedence over organization integrations.
The worker overlays those secrets into the process environment for each run.

Provider-shaped environment keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`,
`OPENROUTER_API_KEY`, `AZURE_API_KEY` / `AZURE_API_BASE`, `PELIAS_API_KEY`, `GEOCODIO_API_KEY`,
`BRAVE_SEARCH_API_KEY`) remain a **CI / operator fallback** when Settings is empty—not the normal
credential-management path. Local bootstrap does **not** copy them into project secrets.

An extraction node with no model set, and no catalog pin, uses `gpt-6-luna` (previously
`gpt-4o-mini`). The worker's `DEFAULT_MODEL` environment value overrides that fallback.

The Settings preset dropdown is generated from LiteLLM's model cost map at process start. LiteLLM
fetches that map from GitHub unless `LITELLM_LOCAL_MODEL_COST_MAP=true`, which forces the JSON
bundled in the installed package. `STYLEBOOK_API_URL` and `SERVICE_API_TOKEN` enable worker/node
access to Stylebook caching and APIs.

Amazon Bedrock (optional):

- Add a custom model in **Settings → AI models** with a `bedrock/` route that names an
  inference profile, for example `bedrock/us.anthropic.claude-haiku-5-5`. Claude refuses the bare
  model id for on-demand calls; the profile prefix (`us.`, `eu.`, `apac.`) follows your region.
- A Bedrock model may have no saved credential. It then uses the standard AWS credential chain:
  `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` (with `AWS_SESSION_TOKEN` for temporary
  credentials), a shared profile through `AWS_PROFILE`, or an instance or task role. Set the region
  with `AWS_REGION_NAME` or `AWS_REGION`. The worker and Core API processes must be able to find
  these credentials themselves; the default Compose file does not pass them into containers (see
  [AWS credentials in local Compose](#aws-credentials-in-local-compose-optional)).
- A saved credential on a Bedrock model is sent as a Bedrock API key.
- Bedrock models work in flow runs, in Stylebook reviews, and in the Settings connection test. A
  Stylebook review with a Bedrock model needs no organization provider key.
- No other provider is affected. A Bedrock route never uses another provider's key.
- Embedding models follow the same rules. For example, add a custom model with the route
  `bedrock/amazon.nova-2-multimodal-embeddings-v1:0` and type **embedding**. See "Embedding models"
  below for the output size.

Embedding models:

- The embedding columns store vectors of any length. Each row records its own embedding model and
  the length of its stored vector (`embedding_model`, `embedding_dimensions`).
- An embedding model can set its output size in `config_json` as `{"embedding_dimensions": 1024}`.
  The embed path then sends that value to LiteLLM as `dimensions`, both when it stores vectors and
  when it embeds a search query. With no value set, no `dimensions` argument is sent and the
  model's default size applies (1,536 for `text-embedding-3-small`). OpenAI `text-embedding-3-*`
  models and Amazon Nova Multimodal Embeddings accept the argument. Through LiteLLM, Nova returns
  3,072 values when no size is set.
- Search and matching compare only vectors from the current embedding model, at the same length:
  - Semantic mention search scores only documents embedded with the query's LiteLLM route.
  - Semantic matching uses only documents from the project's current semantic embedding model.
  - Article semantic search scores only rows with the query's provider model id, and with the same
    model configuration when the row records one.
  - A row from another model, or at another length, is not scored and is not counted.
- So a project that changes its embedding model, or the output size, must re-embed its rows before
  semantic search and matching find them again. To change the model of a project that already has
  embedded rows:
  1. Change the project's semantic embedding model, or its **Output size**, in **Settings → AI
     models**. Also choose the new model on each Embed Text and Embed Images node that names a
     model, so that new rows get the new identity.
  2. Optional: run `backfield reembed --project-id <id> --dry-run`. It writes nothing. For each
     table it reports the rows by embedding identity (model and real vector length), the rows to
     re-embed, and an estimate of the input tokens (about four characters per token, over the
     stored text of each row to re-embed). When the model has no output size set, it cannot know
     the default length, so it reports the rows of the same model as `length_unverified`.
  3. Run `backfield reembed --project-id <id>`. It embeds the text stored on each row (the
     article's embedded text, the image description, the semantic document's search text) with
     the current model, and replaces the vector, `embedding_model`, and `embedding_dimensions`.
     When the model has no output size set, it first embeds one short test text to learn the
     length.
  4. Until the run ends, semantic search and matching return only the rows that are already
     re-embedded. Rows embedded later by the pipeline already have the new identity.
- The command covers article embeddings, image embeddings, and the active person, location, and
  organization semantic documents of the project that are ready, or failed with a kept vector (a
  re-embedded failed document becomes ready). Inactive documents are never read, and pending
  documents are in flight in the worker, so the command leaves both alone. An article or image
  row also needs the current model configuration, because article search requires it. The
  command skips rows that already have the current identity, so a second run changes nothing,
  and a run that stops part way can be started again: it commits after each batch and does not
  redo finished rows. A failed embed call leaves its row unchanged; the command reports the row
  and goes on, and exits with status 1. A row whose text or identity changes during the call is
  left for the pipeline. Batch size and request rate come from `BACKFIELD_REEMBED_BATCH_SIZE` and
  `BACKFIELD_REEMBED_MAX_TEXTS_PER_MINUTE` (see "Advanced"), or from `--batch-size` and
  `--max-texts-per-minute`. Run one re-embed at a time: two runs do not share the rate limit.
- In **Settings → AI models**, the add and edit forms show an optional **Output size** field for an
  embedding model. The field accepts only a positive integer and writes
  `config_json.embedding_dimensions`; a blank field removes the key and keeps the model default.
  An edit keeps every other `config_json` key. Changing the output size later still means a
  re-embed, as above.
- For a custom model with a `bedrock/` route, the credential is optional in the add form. Choose
  **No saved credential** (or leave the field blank) to use the AWS credential chain. Every other
  route still needs a saved credential. The edit form can add a saved credential to a `bedrock/`
  model, or remove it with **No saved credential** so the model goes back to the AWS credential
  chain. One edit can change the route and the credential together.
- In the Core API, `PATCH /v1/organizations/{org_id}/ai-models/{config_id}` treats a missing
  `integration_secret_id` as "no change" and an explicit `null` as "remove the saved credential".
  The API checks the result of the whole request (the stored model with the request applied).
  When a request changes the route or the credential, or sends `null` for the credential, a model
  left with no saved credential must have a `bedrock/` route; otherwise the request is refused with
  a 400 and nothing changes.
- The same settings are available through the Core API as an organization admin:
  `POST /v1/organizations/{org_id}/ai-models` with `name`, `litellm_model`,
  `"model_kind": "embedding"`, `"capabilities": ["embedding"]`, and `config_json`, and
  `PATCH /v1/organizations/{org_id}/ai-models/{config_id}` with `config_json`.

### Stylebook bundles (when used)

- `STYLEBOOK_BUNDLE_S3_BUCKET`: staging bucket for Stylebook import/export. Bundle job routes return
  503 when unset.
- `STYLEBOOK_BUNDLE_S3_PREFIX`: object prefix; defaults to `stylebook-bundles`.
- `AWS_S3_ENDPOINT_URL`: optional S3-compatible endpoint.
- `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optional `AWS_SESSION_TOKEN`: explicit credentials
  when the standard AWS credential chain or task role is unavailable.

Set bundle configuration on both Stylebook API and worker. In local Compose, put bundle variables in
the root `.env`. Do not add an empty `${STYLEBOOK_BUNDLE_S3_BUCKET}` service override: Compose
environment entries take precedence over `env_file` and would mask the configured value.

### AWS credentials in local Compose (optional)

The default `infra/docker-compose.yml` does not pass AWS credentials into containers. A Bedrock model
with no saved credential, or S3 on the credential chain, then fails inside the stack. The opt-in
override `infra/docker-compose.aws.yml` fixes this for a workstation that uses a shared AWS profile,
for example an AWS IAM Identity Center (SSO) profile.

The override changes the `worker`, `core-api`, `agate-api`, and `stylebook-api` services. Each one
makes model or S3 calls: flow runs, the Settings connection test, semantic search, the S3 batch
preflight, and Stylebook bundle staging. For each service, the override:

- Mounts the host's `~/.aws` read-only at `/root/.aws`. The dev images run as root, so this is the
  container user's home. Create `~/.aws` on the host first (`aws sso login` does this). If it is
  missing, Docker can create it as an empty directory owned by root.
- Passes `AWS_PROFILE`, `AWS_REGION`, `AWS_REGION_NAME`, and `AWS_DEFAULT_REGION` when the host shell
  or the root `.env` sets them. LiteLLM reads `AWS_REGION_NAME` or `AWS_REGION`; boto3 reads
  `AWS_DEFAULT_REGION` or the profile's `region`.

To start the stack with the override:

1. Log in on the host: `aws sso login --profile my-sso-profile`.
2. Set `AWS_PROFILE=my-sso-profile`, `AWS_REGION=us-east-1`, and `AWS_DEFAULT_REGION=us-east-1` in
   your shell or in the root `.env`. boto3 (S3) does not read `AWS_REGION`, so set
   `AWS_DEFAULT_REGION` too, unless the profile has a `region`.
3. From the repo root, run
   `docker compose -f infra/docker-compose.yml -f infra/docker-compose.aws.yml --env-file .env up -d --build`.

Always pass `--env-file .env`. Without it, Compose reads `.env` from `infra/` (the project
directory), not from the repo root. The override then passes only the values set in your shell, and
leaves the values that are only in the root `.env` unset in the containers.
`backfield up` and `make up` accept only one Compose file, so use the `docker compose` command above.
The project name stays `infra`, so `backfield down`, `backfield logs`, and `make down` still work on
the stack.

The containers cannot refresh the SSO token, because the mount is read-only. An SSO access token
usually lasts one hour. In its last 15 minutes, a new process in a container fails to get
credentials, and each worker task starts a new process. A host AWS command that runs in that window
refreshes the token in `~/.aws/sso/cache`, and the containers read the new token at once. To keep
the stack working, do one of these on the host:

- Run an AWS command at least every 10 minutes, for example
  `aws sts get-caller-identity --profile my-sso-profile > /dev/null`.
- Run `aws sso login --profile my-sso-profile` again when the token is near its end.

Do not make the mount writable. Root in the container would then write root-owned token files
into your `~/.aws`, and your host user could no longer read them.

S3 Input and S3 Output use the credential chain only when you opt in. Set
`BACKFIELD_S3_USE_CREDENTIAL_CHAIN=1` in the root `.env`; `env_file` already forwards it to these
services.

On EC2, do not use this override. Leave `AWS_PROFILE` unset and do not mount `~/.aws`. The containers
then get the instance role from the instance metadata service (IMDSv2). Docker's bridge network adds
one network hop, so the instance's metadata hop limit (`HttpPutResponseHopLimit`) must be 2 or more.
With a limit of 1, the containers get no credentials.

### Local workspace bootstrap

- `BACKFIELD_LOCAL_BOOTSTRAP`: Agate API startup ensures the default workspace/project. Compose
  defaults to `1`. It does **not** sync provider API keys into project secrets.

This flag does **not** create users or administrators. Provision the first admin with
`backfield init` or `backfield seed` only. See [local setup](../development/local-setup.md).

### Feature gates operators may flip

- `BACKFIELD_PARALLEL_GRAPH_LEVELS`: enables predecessor-ready node execution inside one item.
  Defaults to `1` in Compose; set `0` for sequential topological execution.
- `BACKFIELD_STRICT_CANONICAL_GATES`: deterministic autolink safeguards are enabled when unset or
  set to `1`. Set `0` only for diagnosis.
- `BACKFIELD_WEBHOOKS_ENABLED`: webhook delivery gate (local Compose enables it).
- `BACKFIELD_WEBHOOK_ALLOW_PRIVATE_DESTINATIONS`: allows `http`, localhost, and private webhook
  destinations. Unset or `0` refuses them. `development` allows them only in development mode;
  local Compose sets this value in `infra/development.env`, so private destinations are off when
  `BACKFIELD_ENV` names a deployment. `1` allows them in any environment; set it in the root `.env`
  only for a controlled receiver on a private network (see
  [`webhooks.md`](../development/webhooks.md#destination-policy-ssrf)).

## Advanced

Override these when diagnosing capacity, provider rate limits, soft-timeouts, or public API abuse.
Defaults are tuned for normal local and deployed workloads.

### Database pools and timeouts

- `BACKFIELD_SQLALCHEMY_POOL_SIZE`, `BACKFIELD_SQLALCHEMY_MAX_OVERFLOW`: per-process SQLAlchemy
  pool settings. SQLAlchemy defaults are 5 and 10 when unset. Local Compose APIs use 3 / 2.
- `WORKER_BACKFIELD_SQLALCHEMY_POOL_SIZE` / `WORKER_BACKFIELD_SQLALCHEMY_MAX_OVERFLOW`: mapped onto
  the worker process pool (Compose defaults **2** / **1**).
- `BACKFIELD_PG_STATEMENT_TIMEOUT_MS`, `BACKFIELD_PG_LOCK_TIMEOUT_MS`: PostgreSQL statement and lock
  limits (Compose APIs use 30000 and 5000).
- `PGBOUNCER_DEFAULT_POOL_SIZE`: server connections per db/user (default **32**, capped by
  `MAX_DB_CONNECTIONS=80`).

Each Celery child owns a pool, so worker concurrency multiplies database capacity requirements.

### Celery process hygiene

- `CELERY_PREFETCH_MULTIPLIER`: defaults to 1.
- `CELERY_MAX_TASKS_PER_CHILD`: defaults to 1 to release retained Python heap between articles.
- `CELERY_MAX_MEMORY_PER_CHILD_KB`: defaults to 1048576 (1 GiB).
- `CELERY_LOG_LEVEL`: defaults to `info`.

### Execution timeouts and concurrency

- `AGATE_NODE_TIMEOUT_S`: async node wall-clock timeout; default **1200**.
- `EXTRACT_LLM_ATTEMPT_TIMEOUT_S`: longest a single extract-node model request may take before
  retry; default **120** (capped by the node's `llmTimeout`). `0` gives each request the whole
  budget. The larger second request after a cut-off answer may use the rest of the node's
  `llmTimeout` instead.
- `TASK_SOFT_TIME_LIMIT` / `TASK_HARD_TIME_LIMIT`: Celery limits for processed items; defaults
  **1500** / **1800** (above the node timeout with buffer).
- `TASK_STALE_RUNNING_GRACE_S`: extra time before an over-limit running item is stale; default 300.
- `BATCH_ORPHAN_RUNNING_AFTER_S` / `BATCH_ORPHAN_RECONCILE_INTERVAL_S`: claim recovery; defaults
  120 / 30.
- `CANONICAL_ADJUDICATION_MAX_CONCURRENT`: parallel LLM calls per Backfield Output domain pass;
  default **12**.
- `STYLEBOOK_REVIEW_MAX_CONCURRENT`: parallel LLM calls within one Stylebook review run; default
  the smaller of `CANONICAL_ADJUDICATION_MAX_CONCURRENT` and **3**, so review progress writes stay
  within the worker's small database pool.
- `DBOUTPUT_MAX_CONCURRENT_PERSISTS`: Redis-backed cap on concurrent transactional persistence;
  default **12** (`0` disables). Embedding / connection inference run after the slot is released.
- `DBOUTPUT_PERSIST_LOCK_TTL_S`: persistence-gate lock lifetime; default 1800.

Semantic embedding and automatic connection inference both run **after** the persistence slot is
released (best-effort; failures do not roll back the persisted article).

### Re-embed command

- `BACKFIELD_REEMBED_BATCH_SIZE`: texts per embed call in `backfield reembed`; default **16**.
  The command commits after each batch.
- `BACKFIELD_REEMBED_MAX_TEXTS_PER_MINUTE`: average texts the command sends per minute; default
  **500**. It sends one call at a time. Bedrock counts each text as one request, because LiteLLM
  sends one request per text for Amazon Nova Multimodal Embeddings. The default on-demand quota
  for that model is 2,000 requests per minute per account and Region, and the worker uses the same
  quota, so keep this value well below the quota. The batch size must not exceed this value:
  calls are spaced by their size, so any 60-second window sees at most this value plus one batch
  (516 texts with the defaults). The command does not see the worker's traffic, so the two can
  still exceed the quota together if the worker alone sends more than the rest of it.

### Geocode / Overpass

Fleet-wide geocoder HTTP concurrency (Redis slots; `0` disables that provider's gate):

- `GEOCODE_PELIAS_MAX_CONCURRENT`: default **20**
- `GEOCODE_PELIAS_MAX_RPS`: default **10** (keep at Geocode Earth's hard cap unless quota rises)
- `GEOCODE_NOMINATIM_MAX_CONCURRENT`: default 1
- `NOMINATIM_LOOKUP_BUDGET_S` (60), `NOMINATIM_COOLDOWN_S` (60, `0` off),
  `NOMINATIM_SEARCH_CACHE_TTL_S` (21600, `0` off)
- `GEOCODE_GEOCODIO_MAX_CONCURRENT`: default 8
- `GEOCODE_OVERPASS_MAX_CONCURRENT`: default 3
- `GEOCODE_REQUEST_GATE_TTL_S`: default 120
- `GEOCODE_MAX_CONCURRENT`: per-article GeocodeAgent fan-out; default **10**
- `GEOCODE_DB_MAX_CONCURRENT`: Stylebook cache lookups holding a DB connection at once; default 1

Place names that the rules cannot read (see
[place name fallback](../architecture/place-name-fallback.md)):

- `BACKFIELD_PLACE_NAME_FALLBACK_ORGANIZATION`: the slug of the one organization whose stories may
  ask a model. Default: empty, so nobody asks. It has an effect only when
  `BACKFIELD_NOTICE_ORGANIZATION` has the same slug and both destinations below are valid. The
  Stylebook page of the place names says why it is off. While it is off, an undone answer still
  sends its place to review.
- `BACKFIELD_NOTICE_ORGANIZATION`: the slug of the organization that the notices are for. Default:
  empty, so nothing is sent.
- `BACKFIELD_NOTICE_SNS_TOPIC_ARN`: the Amazon SNS topic for the emails. The worker uses its normal
  AWS credentials and needs `sns:Publish` on this topic. The region comes from the ARN.
- `BACKFIELD_NOTICE_SLACK_WEBHOOK_URL`: a Slack incoming webhook. **It is a secret.** Only an
  address `https://hooks.slack.com/...` is accepted.
- `BACKFIELD_NOTICE_LINK_BASE_URL`: the start of the links to the Stylebook. Default:
  `http://localhost:5175`.
- `BACKFIELD_NOTICE_LINK_HELP`: one line of help at the end of each message. Default: empty.
- `BACKFIELD_NOTICE_PAUSED`: `1` pauses the sender. The notices are kept. Default: `0`.
- `BACKFIELD_NOTICE_DAILY_AT_UTC`: when the daily message is sent, such as `13:00`. Default:
  `13:00`.

Set these on the worker and on the Stylebook API, because the page shows why the fallback is off.
The default Compose file gives the root `.env` to both.

To send a test message to both destinations, also while the fallback is off or the sender is paused,
run this command in the worker container:

```bash
python -m worker.send_test_notice
```

With the default Compose file, from the root of the repository:

```bash
docker compose -f infra/docker-compose.yml --env-file .env exec -T worker python -m worker.send_test_notice
```

It prints `PASS` or `FAIL` for each destination, and it ends with an error code when one of them
failed. `PASS` means that the service accepted the message. Make sure that both messages arrived.

Pelias:

- `PELIAS_BASE_URL`: Pelias API base URL, for example `http://localhost:4000/v1` for a local
  server. Unset means the hosted Geocode.Earth API, and the Pelias calls need `PELIAS_API_KEY`.
  When it names another server and no key is set, backfield calls that server without a key.
  The stand-in value `local-no-key` is never sent. A trailing slash is removed.
- For a local server, set `GEOCODE_PELIAS_MAX_RPS=0` to turn off the shared request-rate cap.
  The 10 requests-per-second default matches the hosted limit.

Overpass:

- `OVERPASS_API_URL`, `OVERPASS_MIRROR_URLS`, `OVERPASS_USER_AGENT`
- `OVERPASS_MAX_CONCURRENT` (default **4**), `OVERPASS_QUERY_STAGGER_S` (default **0.5**)
- `OVERPASS_LOOKUP_BUDGET_S` (45), `OVERPASS_REQUEST_TIMEOUT_S` (30),
  `OVERPASS_ATTEMPTS_PER_ENDPOINT` (2), `OVERPASS_COOLDOWN_S` (60, `0` off)

Prefer lowering `S3_BATCH_MAX_INFLIGHT` or worker concurrency over raising Pelias RPS when
soft-timeouts appear.

### S3 / JSON batch intake

- `S3_BATCH_MAX_INFLIGHT`: sliding window of in-flight processed items; default **100** (`0` =
  unlimited). Dispatch interleaves longest and shortest article bodies.
- `S3_BATCH_INTAKE_CHUNK_SIZE` (50), `S3_BATCH_FETCH_WORKERS` (16), `S3_BATCH_RAMP_SECONDS` (60):
  streaming intake for large prefixes.

### Public API rate limits and cleanup ceilings

- `BACKFIELD_PUBLIC_RATE_LIMIT_ENABLED`: defaults to `1`.
- `BACKFIELD_PUBLIC_RATE_LIMITS`: optional JSON object overriding per-key per-minute buckets.
  Defaults: `{"reads":600,"search":60,"runs":5,"cleanup_export":30}`. Project-aggregate buckets are
  four times each per-key limit. Redis errors fail open.
- Legacy single-bucket vars (`BACKFIELD_PUBLIC_RATE_LIMIT_READS_PER_MINUTE`, `_SEARCH_`, `_RUNS_`,
  `_CLEANUP_EXPORT_`) still work when set; a bucket named in the JSON object wins over its legacy
  var.
- `BACKFIELD_CLEANUP_SNIPPET_MAX_CHARS`: longest cleanup evidence snippet; default 500 (`0` off).
- `BACKFIELD_CLEANUP_CEILINGS`: optional JSON object overriding per-run apply caps. Defaults:
  `{"merge":5000,"edit":5000,"alias":5000,"dismissal":5000,"decision":5000,"retirement":500,"deletion":200}`.
- Legacy `BACKFIELD_CLEANUP_CEILING_<OPERATION>` single keys still work when set.
- `BACKFIELD_REVIEW_CONFIRM_MODEL_CALLS`: estimated AI calls above which starting a Stylebook
  review needs explicit confirmation (the start request answers `409` with the estimate until it
  is resent with `confirm`). Default 5000; `0` asks whenever any AI calls are expected. Read by the Stylebook API and Core
  API when estimating or starting a review.

### Flow S3

Configure S3 Input and S3 Output credentials through project or organization integrations. Bucket,
prefix, and region remain flow-node settings. Worker environment credentials are a compatibility
fallback. `AGATE_TIMEZONE` controls S3 Output date partitions (default `America/Chicago`).

An optional role ARN (`platform.storage.s3_role_arn`, worker env `BACKFIELD_S3_ROLE_ARN`) tells the
worker to call `sts:AssumeRole` with those keys on each flow S3 client. Stylebook bundle storage
does not assume this role.

AWS credential chain for flow S3 (optional):

- `BACKFIELD_S3_USE_CREDENTIAL_CHAIN` (`1`, `true`, or `yes`) lets S3 Input, S3 Output, and S3
  batch intake run without saved access keys. Set it on the worker, Agate API, and Core API (the
  APIs check the S3 folder before they create a run). It is read from the process environment
  only; a project or organization secret with this name does not turn it on or off.
- With the setting on and no access key or secret saved or set, flow S3 uses the standard AWS
  credential chain: a shared profile through `AWS_PROFILE` (for example AWS SSO), or an instance
  or task role. The process must be able to find these credentials itself. A saved secret that
  would choose the chain identity, such as `AWS_PROFILE`, is refused with an error.
- Saved or set access keys always take precedence, with or without the setting. A saved key without
  its pair is still an error.
- A role ARN with no access keys is assumed with the chain identity as the source.
- With the setting off, missing keys fail with the same error as before.
- Every project without saved keys then uses the identity of the process. A project or organization
  that saves only a role ARN can make the process assume any role that trusts that identity. Turn
  the setting on only where every organization may use that identity.

### Run execution context (not operator config)

The worker binds project / organization / graph / run identity through a typed
`run_execution_context` for each task. Nodes read that context instead of ambient
`BACKFIELD_PROJECT_ID`-style environment injection. Legacy env fallbacks remain for unit tests and
ad-hoc scripts.

/**
 * Organization AI model catalog helpers for Settings → AI models.
 * Core API owns preset lists; this module handles generative vs similarity-search UX.
 */

import type {
  AiModelConfigCreateInput,
  AiModelConfigPatchInput,
  AiModelConfigRow,
  CuratedAiModelOption,
} from '@/lib/core-api'

export type AiModelKind = 'generative' | 'embedding' | 'decision'

export const DECISION_CAPABILITY = 'decision'

export const GENERATIVE_CAPABILITY_KEYS = ['text', 'json', 'vision'] as const
export const EMBEDDING_CAPABILITY = 'embedding'

/** Core API / worker role for semantic document and query embeddings. */
export const SEMANTIC_EMBEDDING_DEFAULT_ROLE = 'semantic.embedding'

/** Core API role for the project default generative model (HyDE, headless LLM uses). */
export const GENERATIVE_DEFAULT_ROLE = 'generative.default'

/** Known embedding preset ids (API `model_kind` is authoritative). */
export const EMBEDDING_CURATED_PRESET_IDS = [
  'openai:text-embedding-3-small',
  'openai:text-embedding-3-large',
] as const

const EMBEDDING_CURATED_PRESET_ID_SET = new Set<string>(EMBEDDING_CURATED_PRESET_IDS)

export function normalizeModelKind(raw: string | undefined | null): AiModelKind {
  if (raw === 'embedding') return 'embedding'
  if (raw === 'decision') return 'decision'
  return 'generative'
}

/** User-facing label for catalog row kind badges and form copy. */
export function modelKindLabel(kind: AiModelKind): string {
  if (kind === 'embedding') return 'Embedding'
  if (kind === 'decision') return 'Decision'
  return 'Generative'
}

export function customModelPickerLead(kind: AiModelKind): string {
  if (kind === 'embedding') return 'Choose a provider embedding model from '
  if (kind === 'decision') return 'Choose a decision model from '
  return 'Choose any LiteLLM supported model from '
}

export function customModelRoutingPlaceholder(kind: AiModelKind): string {
  if (kind === 'embedding') return 'ex. openai/text-embedding-3-small'
  if (kind === 'decision') return 'ex. typesafe/jev-latest'
  return 'ex. azure_ai/claude-haiku-4-5'
}

export function inferCuratedOptionKind(option: CuratedAiModelOption): AiModelKind {
  if (option.model_kind === 'decision' || option.model_kind === 'embedding') {
    return option.model_kind
  }
  if (option.capabilities.includes(DECISION_CAPABILITY)) {
    return 'decision'
  }
  if (option.capabilities.includes(EMBEDDING_CAPABILITY)) {
    return 'embedding'
  }
  if (EMBEDDING_CURATED_PRESET_ID_SET.has(option.curated_id)) {
    return 'embedding'
  }
  return 'generative'
}

export function filterCuratedOptionsByKind(
  options: CuratedAiModelOption[],
  kind: AiModelKind,
): CuratedAiModelOption[] {
  return options.filter((o) => inferCuratedOptionKind(o) === kind)
}

export function normalizeGenerativeCapabilities(selected: Set<string>): string[] {
  return GENERATIVE_CAPABILITY_KEYS.filter((k) => selected.has(k))
}

export function resolveCapabilitiesForKind(
  kind: AiModelKind,
  selectedGenerativeCaps: Set<string>,
): string[] {
  if (kind === 'embedding') {
    return [EMBEDDING_CAPABILITY]
  }
  if (kind === 'decision') {
    return [DECISION_CAPABILITY]
  }
  return normalizeGenerativeCapabilities(selectedGenerativeCaps)
}

/** Capabilities sent on create for a curated preset (from API option, not checkbox state). */
export function resolvePresetCapabilities(option: CuratedAiModelOption | undefined): string[] {
  if (!option) return []
  const kind = inferCuratedOptionKind(option)
  if (kind === 'embedding') {
    return [EMBEDDING_CAPABILITY]
  }
  if (kind === 'decision') {
    return [DECISION_CAPABILITY]
  }
  return normalizeGenerativeCapabilities(new Set(option.capabilities))
}

/** `config_json` key that holds an embedding model's output size (Core API contract). */
export const EMBEDDING_DIMENSIONS_CONFIG_KEY = 'embedding_dimensions'

/**
 * Select value for "no saved credential". A Radix select item cannot use an empty value, so
 * the form uses this marker and maps it back to "no credential" before it calls the API.
 */
export const NO_SAVED_CREDENTIAL = '__no_saved_credential__'

/**
 * True when a custom model may be saved with no credential. Mirrors the Core API rule:
 * only an Amazon Bedrock route (`bedrock/...`) can fall back to the AWS access of the server.
 */
export function credentialOptionalForRoute(litellmModel: string): boolean {
  return litellmModel.trim().toLowerCase().startsWith('bedrock/')
}

export type CredentialChoice =
  | { ok: true; integrationSecretId: number | null }
  | { ok: false; error: string }

/** Turns the credential select value into a saved credential id, or `null` when none is allowed. */
export function resolveCredentialChoice(selected: string, litellmModel: string): CredentialChoice {
  const raw = selected.trim()
  if (raw === '' || raw === NO_SAVED_CREDENTIAL) {
    if (credentialOptionalForRoute(litellmModel)) {
      return { ok: true, integrationSecretId: null }
    }
    return { ok: false, error: 'Choose a saved API credential for this model.' }
  }
  const sid = Number(raw)
  if (!Number.isSafeInteger(sid) || sid <= 0) {
    return { ok: false, error: 'Choose a saved API credential for this model.' }
  }
  return { ok: true, integrationSecretId: sid }
}

export type EmbeddingDimensionsParse =
  | { ok: true; value: number | null }
  | { ok: false; error: string }

const OUTPUT_SIZE_ERROR = 'Output size must be a whole number greater than zero.'

/**
 * Parses the optional output-size field. Blank means "use the model's default size".
 * Same rule as the Core API: a set value must be a positive integer.
 */
export function parseEmbeddingDimensions(raw: string): EmbeddingDimensionsParse {
  const text = raw.trim()
  if (text === '') return { ok: true, value: null }
  if (!/^\d+$/.test(text)) return { ok: false, error: OUTPUT_SIZE_ERROR }
  const value = Number(text)
  if (!Number.isSafeInteger(value) || value <= 0) return { ok: false, error: OUTPUT_SIZE_ERROR }
  return { ok: true, value }
}

/** The stored output size as form text (blank when unset or not a positive integer). */
export function embeddingDimensionsFieldValue(
  configJson: Record<string, unknown> | null | undefined,
): string {
  const raw = configJson?.[EMBEDDING_DIMENSIONS_CONFIG_KEY]
  if (typeof raw === 'number' && Number.isSafeInteger(raw) && raw > 0) return String(raw)
  return ''
}

/**
 * Returns `configJson` with the output size set, or removed when `dimensions` is `null`.
 * Other keys are kept. Returns `null` when nothing is left and nothing was stored before.
 */
export function withEmbeddingDimensions(
  configJson: Record<string, unknown> | null | undefined,
  dimensions: number | null,
): Record<string, unknown> | null {
  const next: Record<string, unknown> = { ...(configJson ?? {}) }
  if (dimensions == null) delete next[EMBEDDING_DIMENSIONS_CONFIG_KEY]
  else next[EMBEDDING_DIMENSIONS_CONFIG_KEY] = dimensions
  if (configJson == null && Object.keys(next).length === 0) return null
  return next
}

function embeddingConfigForCreate(
  kind: AiModelKind,
  dimensions: number | null | undefined,
): Pick<AiModelConfigCreateInput, 'config_json'> {
  if (kind !== 'embedding' || dimensions == null) return {}
  return { config_json: { [EMBEDDING_DIMENSIONS_CONFIG_KEY]: dimensions } }
}

export function buildPresetCreateBody(input: {
  curatedId: string
  option: CuratedAiModelOption | undefined
  name?: string
  integrationSecretId: number
  currency: string
  prices?: Pick<AiModelConfigCreateInput, 'input_token_price' | 'output_token_price'>
  embeddingDimensions?: number | null
}): AiModelConfigCreateInput {
  const kind = input.option ? inferCuratedOptionKind(input.option) : 'generative'
  const caps = resolvePresetCapabilities(input.option)
  const body: AiModelConfigCreateInput = {
    curated_id: input.curatedId,
    name: input.name?.trim() || undefined,
    capabilities: caps,
    currency: input.currency,
    integration_secret_id: input.integrationSecretId,
    ...input.prices,
    ...embeddingConfigForCreate(kind, input.embeddingDimensions),
  }
  if (kind === 'embedding' || kind === 'decision') {
    body.model_kind = kind
  }
  return body
}

export function buildCustomCreateBody(input: {
  kind: AiModelKind
  name: string
  litellmModel: string
  /** `null` only for a route that may run with no saved credential (see `credentialOptionalForRoute`). */
  integrationSecretId: number | null
  selectedGenerativeCaps: Set<string>
  currency: string
  prices?: Pick<AiModelConfigCreateInput, 'input_token_price' | 'output_token_price'>
  embeddingDimensions?: number | null
}): AiModelConfigCreateInput {
  const caps = resolveCapabilitiesForKind(input.kind, input.selectedGenerativeCaps)
  const body: AiModelConfigCreateInput = {
    name: input.name.trim(),
    litellm_model: input.litellmModel.trim(),
    model_kind: input.kind,
    capabilities: caps,
    currency: input.currency,
    ...input.prices,
    ...embeddingConfigForCreate(input.kind, input.embeddingDimensions),
  }
  if (input.integrationSecretId != null) {
    body.integration_secret_id = input.integrationSecretId
  }
  return body
}

export type CreateBodyResult =
  | { ok: true; body: AiModelConfigCreateInput }
  | { ok: false; error: string }

/**
 * Credential and output-size checks for the custom tab of the add form, then the create body.
 * `credential` is the select value; `embeddingDimensions` is the output-size field text.
 */
export function buildCustomCreateFromForm(input: {
  kind: AiModelKind
  name: string
  litellmModel: string
  credential: string
  embeddingDimensions: string
  selectedGenerativeCaps: Set<string>
  currency: string
  prices?: Pick<AiModelConfigCreateInput, 'input_token_price' | 'output_token_price'>
}): CreateBodyResult {
  const credential = resolveCredentialChoice(input.credential, input.litellmModel)
  if (!credential.ok) return credential
  const dims =
    input.kind === 'embedding'
      ? parseEmbeddingDimensions(input.embeddingDimensions)
      : ({ ok: true, value: null } as const)
  if (!dims.ok) return dims
  return {
    ok: true,
    body: buildCustomCreateBody({
      kind: input.kind,
      name: input.name,
      litellmModel: input.litellmModel,
      integrationSecretId: credential.integrationSecretId,
      selectedGenerativeCaps: input.selectedGenerativeCaps,
      currency: input.currency,
      prices: input.prices,
      embeddingDimensions: dims.value,
    }),
  }
}

export type EditPatchFields = Pick<
  AiModelConfigPatchInput,
  'litellm_model' | 'integration_secret_id' | 'config_json'
>

export type EditPatchResult = { ok: true; patch: EditPatchFields } | { ok: false; error: string }

/**
 * Routing, credential, and output-size part of an edit. Sends only fields that changed, so a
 * model with no saved credential can be saved without touching its credential or route.
 */
export function buildEditRoutingPatch(
  row: Pick<AiModelConfigRow, 'model_kind' | 'litellm_model' | 'integration_secret_id' | 'config_json'>,
  form: { litellmModel: string; integrationSecretId: string; embeddingDimensions: string },
): EditPatchResult {
  const patch: EditPatchFields = {}
  const storedRoute = row.litellm_model?.trim() ?? ''
  const usesLitellmRouting = storedRoute !== ''
  const route = usesLitellmRouting ? form.litellmModel.trim() : ''
  if (usesLitellmRouting && !route) {
    return { ok: false, error: 'Model routing string is required for this model.' }
  }

  // A saved credential cannot be removed through the API, and a preset always needs one.
  const credentialMayBeEmpty =
    row.integration_secret_id == null && usesLitellmRouting && credentialOptionalForRoute(route)
  const credential = resolveCredentialChoice(
    form.integrationSecretId,
    credentialMayBeEmpty ? route : '',
  )
  if (!credential.ok) return { ok: false, error: 'Choose an API credential.' }
  if (
    credential.integrationSecretId != null &&
    credential.integrationSecretId !== row.integration_secret_id
  ) {
    patch.integration_secret_id = credential.integrationSecretId
  }

  if (usesLitellmRouting && route !== storedRoute) {
    if (row.integration_secret_id == null) {
      // The API checks the stored credential before it applies a new one, so the two
      // changes cannot go in one save.
      return {
        ok: false,
        error:
          credential.integrationSecretId != null
            ? 'Put the model routing string back and save the new credential first. ' +
              'Then change the routing string in a second edit.'
            : 'Put the model routing string back, choose a saved credential, and save first. ' +
              'Then change the routing string in a second edit.',
      }
    }
    patch.litellm_model = route
  }

  if (normalizeModelKind(row.model_kind) === 'embedding') {
    const dims = parseEmbeddingDimensions(form.embeddingDimensions)
    if (!dims.ok) return { ok: false, error: dims.error }
    const stored = parseEmbeddingDimensions(embeddingDimensionsFieldValue(row.config_json))
    const storedValue = stored.ok ? stored.value : null
    if (dims.value !== storedValue) {
      patch.config_json = withEmbeddingDimensions(row.config_json, dims.value)
    }
  }
  return { ok: true, patch }
}

export function defaultGenerativeCaps(): Set<string> {
  return new Set(['text', 'json'])
}

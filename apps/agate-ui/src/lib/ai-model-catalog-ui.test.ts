import { describe, expect, it } from 'vitest'
import {
  buildCustomCreateBody,
  buildCustomCreateFromForm,
  buildEditRoutingPatch,
  buildPresetCreateBody,
  credentialOptionalForRoute,
  EMBEDDING_CURATED_PRESET_IDS,
  embeddingDimensionsFieldValue,
  NO_SAVED_CREDENTIAL,
  parseEmbeddingDimensions,
  resolveCredentialChoice,
  withEmbeddingDimensions,
  filterCuratedOptionsByKind,
  inferCuratedOptionKind,
  modelKindLabel,
  normalizeGenerativeCapabilities,
  resolveCapabilitiesForKind,
  resolvePresetCapabilities,
} from '@/lib/ai-model-catalog-ui'
import type { CuratedAiModelOption } from '@/lib/core-api'

const generativePreset: CuratedAiModelOption = {
  curated_id: 'openai:gpt-5-nano',
  provider: 'openai',
  provider_model_id: 'gpt-5-nano',
  label: 'GPT-5 Nano',
  model_kind: 'generative',
  capabilities: ['text', 'json'],
}

const embeddingPreset: CuratedAiModelOption = {
  curated_id: 'openai:text-embedding-3-small',
  provider: 'openai',
  provider_model_id: 'text-embedding-3-small',
  label: 'text-embedding-3-small',
  model_kind: 'embedding',
  capabilities: ['embedding'],
}

describe('filterCuratedOptionsByKind', () => {
  it('splits generative and embedding presets', () => {
    const all = [generativePreset, embeddingPreset]
    expect(filterCuratedOptionsByKind(all, 'generative')).toEqual([generativePreset])
    expect(filterCuratedOptionsByKind(all, 'embedding')).toEqual([embeddingPreset])
  })
})

describe('resolveCapabilitiesForKind', () => {
  it('locks embedding to the embedding capability', () => {
    expect(resolveCapabilitiesForKind('embedding', new Set(['text']))).toEqual(['embedding'])
  })

  it('keeps generative capability selection', () => {
    expect(resolveCapabilitiesForKind('generative', new Set(['text', 'vision']))).toEqual([
      'text',
      'vision',
    ])
  })
})

describe('resolvePresetCapabilities', () => {
  it('uses embedding capability for embedding presets', () => {
    expect(resolvePresetCapabilities(embeddingPreset)).toEqual(['embedding'])
  })

  it('filters generative preset capabilities to known keys', () => {
    expect(resolvePresetCapabilities(generativePreset)).toEqual(['text', 'json'])
  })
})

describe('buildPresetCreateBody', () => {
  it('includes model_kind for embedding presets', () => {
    const body = buildPresetCreateBody({
      curatedId: embeddingPreset.curated_id,
      option: embeddingPreset,
      integrationSecretId: 42,
      currency: 'USD',
    })
    expect(body.model_kind).toBe('embedding')
    expect(body.capabilities).toEqual(['embedding'])
    expect(body.curated_id).toBe('openai:text-embedding-3-small')
  })

  it('omits model_kind for generative presets', () => {
    const body = buildPresetCreateBody({
      curatedId: generativePreset.curated_id,
      option: generativePreset,
      name: 'Fast',
      integrationSecretId: 7,
      currency: 'USD',
    })
    expect(body.model_kind).toBeUndefined()
    expect(body.capabilities).toEqual(['text', 'json'])
  })
})

describe('buildCustomCreateBody', () => {
  it('builds a custom embedding row', () => {
    const body = buildCustomCreateBody({
      kind: 'embedding',
      name: 'Custom embed',
      litellmModel: 'openai/text-embedding-3-large',
      integrationSecretId: 3,
      selectedGenerativeCaps: new Set(['text']),
      currency: 'EUR',
    })
    expect(body).toMatchObject({
      model_kind: 'embedding',
      capabilities: ['embedding'],
      litellm_model: 'openai/text-embedding-3-large',
      currency: 'EUR',
    })
  })

  it('builds a custom generative row from selected caps', () => {
    const body = buildCustomCreateBody({
      kind: 'generative',
      name: 'Custom chat',
      litellmModel: 'together_ai/meta-llama/Llama-3-70b-chat-hf',
      integrationSecretId: 3,
      selectedGenerativeCaps: new Set(['text']),
      currency: 'USD',
    })
    expect(body.model_kind).toBe('generative')
    expect(body.capabilities).toEqual(['text'])
  })
})

describe('normalizeGenerativeCapabilities', () => {
  it('drops embedding from generative selections', () => {
    expect(normalizeGenerativeCapabilities(new Set(['text', 'embedding']))).toEqual(['text'])
  })
})

describe('inferCuratedOptionKind', () => {
  it('recognizes known embedding preset ids even without model_kind', () => {
    const withoutKind: CuratedAiModelOption = {
      ...embeddingPreset,
      model_kind: undefined,
      capabilities: [],
    }
    expect(inferCuratedOptionKind(withoutKind)).toBe('embedding')
  })

  it('lists the OpenAI embedding presets', () => {
    expect(EMBEDDING_CURATED_PRESET_IDS).toEqual([
      'openai:text-embedding-3-small',
      'openai:text-embedding-3-large',
    ])
  })
})

const decisionPreset: CuratedAiModelOption = {
  curated_id: 'typesafe:jev-latest',
  provider: 'typesafe',
  provider_model_id: 'jev-latest',
  label: 'Jev Latest',
  model_kind: 'decision',
  capabilities: ['decision'],
}

describe('filterCuratedOptionsByKind', () => {
  it('keeps decision presets out of generative and embedding lists', () => {
    const all = [generativePreset, embeddingPreset, decisionPreset]
    expect(filterCuratedOptionsByKind(all, 'decision')).toEqual([decisionPreset])
    expect(filterCuratedOptionsByKind(all, 'generative')).toEqual([generativePreset])
  })
})

describe('buildPresetCreateBody', () => {
  it('includes model_kind for decision presets', () => {
    const body = buildPresetCreateBody({
      curatedId: decisionPreset.curated_id,
      option: decisionPreset,
      integrationSecretId: 9,
      currency: 'USD',
    })
    expect(body.model_kind).toBe('decision')
    expect(body.capabilities).toEqual(['decision'])
  })
})

describe('modelKindLabel', () => {
  it('uses product-facing labels', () => {
    expect(modelKindLabel('generative')).toBe('Generative')
    expect(modelKindLabel('embedding')).toBe('Embedding')
    expect(modelKindLabel('decision')).toBe('Decision')
  })
})

const BEDROCK_CHAT_ROUTE = 'bedrock/us.anthropic.claude-haiku-5-5'
const BEDROCK_EMBED_ROUTE = 'bedrock/amazon.nova-2-multimodal-embeddings-v1:0'

/** Runs the add form's custom-tab helper with the fields these tests vary. */
function customCreateFromForm(form: {
  kind: 'generative' | 'embedding'
  route: string
  credential: string
  outputSize?: string
}) {
  return buildCustomCreateFromForm({
    kind: form.kind,
    name: 'Model',
    litellmModel: form.route,
    credential: form.credential,
    embeddingDimensions: form.outputSize ?? '',
    selectedGenerativeCaps: new Set(['text', 'json']),
    currency: 'USD',
  })
}

describe('credentialOptionalForRoute', () => {
  it('matches only a bedrock/ route, like the Core API', () => {
    expect(credentialOptionalForRoute(BEDROCK_CHAT_ROUTE)).toBe(true)
    expect(credentialOptionalForRoute('  Bedrock/amazon.titan-embed-text-v2:0 ')).toBe(true)
    expect(credentialOptionalForRoute('openai/gpt-5-nano')).toBe(false)
    expect(credentialOptionalForRoute('azure_ai/bedrock/x')).toBe(false)
    expect(credentialOptionalForRoute('')).toBe(false)
  })
})

describe('add form: Bedrock model with no saved credential', () => {
  it('saves a Bedrock chat model with no integration_secret_id', () => {
    for (const choice of ['', NO_SAVED_CREDENTIAL]) {
      const result = customCreateFromForm({
        kind: 'generative',
        route: BEDROCK_CHAT_ROUTE,
        credential: choice,
      })
      expect(result.ok).toBe(true)
      if (!result.ok) throw new Error(result.error)
      expect(result.body.litellm_model).toBe(BEDROCK_CHAT_ROUTE)
      expect('integration_secret_id' in result.body).toBe(false)
      expect('config_json' in result.body).toBe(false)
    }
  })

  it('saves a Bedrock embedding model with output size 1024 and no credential', () => {
    const result = customCreateFromForm({
      kind: 'embedding',
      route: BEDROCK_EMBED_ROUTE,
      credential: NO_SAVED_CREDENTIAL,
      outputSize: '1024',
    })
    if (!result.ok) throw new Error(result.error)
    expect(result.body).toMatchObject({
      litellm_model: BEDROCK_EMBED_ROUTE,
      model_kind: 'embedding',
      capabilities: ['embedding'],
      config_json: { embedding_dimensions: 1024 },
    })
    expect('integration_secret_id' in result.body).toBe(false)
  })

  it('still sends a saved credential when one is chosen for a Bedrock route', () => {
    const result = customCreateFromForm({
      kind: 'generative',
      route: BEDROCK_CHAT_ROUTE,
      credential: '12',
    })
    if (!result.ok) throw new Error(result.error)
    expect(result.body.integration_secret_id).toBe(12)
  })

  it('ignores the output-size field for a generative model', () => {
    const result = customCreateFromForm({
      kind: 'generative',
      route: BEDROCK_CHAT_ROUTE,
      credential: '',
      outputSize: 'not a number',
    })
    if (!result.ok) throw new Error(result.error)
    expect('config_json' in result.body).toBe(false)
  })

  it('leaves config_json out when the embedding output size is blank', () => {
    const result = customCreateFromForm({
      kind: 'embedding',
      route: BEDROCK_EMBED_ROUTE,
      credential: '',
      outputSize: '  ',
    })
    if (!result.ok) throw new Error(result.error)
    expect('config_json' in result.body).toBe(false)
  })
})

describe('add form: every other route still needs a saved credential', () => {
  it.each(['', NO_SAVED_CREDENTIAL, 'abc', '0'])('rejects credential %j for a non-Bedrock route', (choice) => {
    const result = customCreateFromForm({
      kind: 'generative',
      route: 'openai/gpt-5-nano',
      credential: choice,
    })
    expect(result).toEqual({ ok: false, error: 'Choose a saved API credential for this model.' })
  })

  it('accepts a saved credential for a non-Bedrock route', () => {
    expect(resolveCredentialChoice('7', 'openai/gpt-5-nano')).toEqual({
      ok: true,
      integrationSecretId: 7,
    })
  })
})

describe('parseEmbeddingDimensions', () => {
  it('treats blank as the model default', () => {
    expect(parseEmbeddingDimensions('')).toEqual({ ok: true, value: null })
    expect(parseEmbeddingDimensions('   ')).toEqual({ ok: true, value: null })
  })

  it('accepts a positive integer', () => {
    expect(parseEmbeddingDimensions('1024')).toEqual({ ok: true, value: 1024 })
    expect(parseEmbeddingDimensions(' 256 ')).toEqual({ ok: true, value: 256 })
    expect(parseEmbeddingDimensions('1')).toEqual({ ok: true, value: 1 })
  })

  it.each(['0', '-1', '-1024', '1.5', '1024.0', 'abc', '1e3', '0x10', '+5', '12 34', '99999999999999999999'])(
    'rejects %j',
    (raw) => {
      expect(parseEmbeddingDimensions(raw)).toEqual({
        ok: false,
        error: 'Output size must be a whole number greater than zero.',
      })
    },
  )

  it('rejects an invalid output size before a create body is built', () => {
    expect(
      customCreateFromForm({
        kind: 'embedding',
        route: BEDROCK_EMBED_ROUTE,
        credential: '',
        outputSize: '0',
      }).ok,
    ).toBe(false)
  })
})

describe('buildPresetCreateBody output size', () => {
  it('writes the output size for an embedding preset', () => {
    const body = buildPresetCreateBody({
      curatedId: embeddingPreset.curated_id,
      option: embeddingPreset,
      integrationSecretId: 4,
      currency: 'USD',
      embeddingDimensions: 512,
    })
    expect(body.config_json).toEqual({ embedding_dimensions: 512 })
  })

  it('never writes an output size for a generative preset', () => {
    const body = buildPresetCreateBody({
      curatedId: generativePreset.curated_id,
      option: generativePreset,
      integrationSecretId: 4,
      currency: 'USD',
      embeddingDimensions: 512,
    })
    expect('config_json' in body).toBe(false)
  })
})

describe('output size in config_json', () => {
  it('reads only a positive integer back into the field', () => {
    expect(embeddingDimensionsFieldValue({ embedding_dimensions: 1024 })).toBe('1024')
    expect(embeddingDimensionsFieldValue({ embedding_dimensions: '1024' })).toBe('')
    expect(embeddingDimensionsFieldValue(null)).toBe('')
  })

  it('keeps other config_json keys when it sets or clears the output size', () => {
    const stored = { embedding_dimensions: 1024, extra: 'keep' }
    expect(withEmbeddingDimensions(stored, 256)).toEqual({ embedding_dimensions: 256, extra: 'keep' })
    expect(withEmbeddingDimensions(stored, null)).toEqual({ extra: 'keep' })
    expect(stored).toEqual({ embedding_dimensions: 1024, extra: 'keep' })
    expect(withEmbeddingDimensions(null, 1024)).toEqual({ embedding_dimensions: 1024 })
    expect(withEmbeddingDimensions(null, null)).toBeNull()
  })
})

describe('edit form: Bedrock model with no saved credential', () => {
  const novaRow = {
    model_kind: 'embedding',
    litellm_model: BEDROCK_EMBED_ROUTE,
    integration_secret_id: null,
    config_json: { embedding_dimensions: 1024, note: 'keep me' },
  }

  it('keeps the credential empty and changes the output size', () => {
    const result = buildEditRoutingPatch(novaRow, {
      litellmModel: BEDROCK_EMBED_ROUTE,
      integrationSecretId: '',
      embeddingDimensions: '256',
    })
    expect(result).toEqual({
      ok: true,
      patch: { config_json: { embedding_dimensions: 256, note: 'keep me' } },
    })
  })

  it('accepts the explicit "no saved credential" choice', () => {
    const result = buildEditRoutingPatch(novaRow, {
      litellmModel: BEDROCK_EMBED_ROUTE,
      integrationSecretId: NO_SAVED_CREDENTIAL,
      embeddingDimensions: '1024',
    })
    expect(result).toEqual({ ok: true, patch: {} })
  })

  it('clears only the output size when the field is emptied', () => {
    const result = buildEditRoutingPatch(novaRow, {
      litellmModel: BEDROCK_EMBED_ROUTE,
      integrationSecretId: '',
      embeddingDimensions: '',
    })
    expect(result).toEqual({ ok: true, patch: { config_json: { note: 'keep me' } } })
  })

  it('saves a Bedrock chat model with no credential and sends no routing or credential', () => {
    const result = buildEditRoutingPatch(
      {
        model_kind: 'generative',
        litellm_model: BEDROCK_CHAT_ROUTE,
        integration_secret_id: null,
        config_json: null,
      },
      { litellmModel: BEDROCK_CHAT_ROUTE, integrationSecretId: '', embeddingDimensions: '512' },
    )
    expect(result).toEqual({ ok: true, patch: {} })
  })

  it('rejects an invalid output size on edit', () => {
    for (const bad of ['0', '-3', '2.5', 'x']) {
      const result = buildEditRoutingPatch(novaRow, {
        litellmModel: BEDROCK_EMBED_ROUTE,
        integrationSecretId: '',
        embeddingDimensions: bad,
      })
      expect(result.ok).toBe(false)
    }
  })

  it('adds a saved credential when one is chosen', () => {
    const result = buildEditRoutingPatch(novaRow, {
      litellmModel: BEDROCK_EMBED_ROUTE,
      integrationSecretId: '9',
      embeddingDimensions: '1024',
    })
    expect(result).toEqual({ ok: true, patch: { integration_secret_id: 9 } })
  })

  it('changes the route of a model with none to another Bedrock route in one save', () => {
    const route = 'bedrock/amazon.titan-embed-text-v2:0'
    const result = buildEditRoutingPatch(novaRow, {
      litellmModel: route,
      integrationSecretId: '',
      embeddingDimensions: '1024',
    })
    expect(result).toEqual({ ok: true, patch: { litellm_model: route } })
  })

  it('changes the route and adds a credential in one save', () => {
    const route = 'openai/text-embedding-3-small'
    const result = buildEditRoutingPatch(novaRow, {
      litellmModel: route,
      integrationSecretId: '9',
      embeddingDimensions: '1024',
    })
    expect(result).toEqual({
      ok: true,
      patch: { integration_secret_id: 9, litellm_model: route },
    })
  })

  it('requires a credential when the route is changed away from Bedrock', () => {
    const result = buildEditRoutingPatch(novaRow, {
      litellmModel: 'openai/text-embedding-3-small',
      integrationSecretId: '',
      embeddingDimensions: '1024',
    })
    expect(result).toEqual({ ok: false, error: 'Choose an API credential.' })
  })
})

describe('edit form: models with a saved credential', () => {
  const openAiRow = {
    model_kind: 'generative',
    litellm_model: 'openai/gpt-5-nano',
    integration_secret_id: 3,
    config_json: null,
  }

  it('still requires a credential for a non-Bedrock custom model', () => {
    const result = buildEditRoutingPatch(openAiRow, {
      litellmModel: 'openai/gpt-5-nano',
      integrationSecretId: '',
      embeddingDimensions: '',
    })
    expect(result).toEqual({ ok: false, error: 'Choose an API credential.' })
  })

  it('removes the saved credential of a Bedrock model with "no saved credential"', () => {
    const result = buildEditRoutingPatch(
      { ...openAiRow, litellm_model: BEDROCK_CHAT_ROUTE },
      { litellmModel: BEDROCK_CHAT_ROUTE, integrationSecretId: NO_SAVED_CREDENTIAL, embeddingDimensions: '' },
    )
    expect(result).toEqual({ ok: true, patch: { integration_secret_id: null } })
  })

  it('removes the saved credential when the field is empty on a Bedrock route', () => {
    const result = buildEditRoutingPatch(
      { ...openAiRow, litellm_model: BEDROCK_CHAT_ROUTE },
      { litellmModel: BEDROCK_CHAT_ROUTE, integrationSecretId: '', embeddingDimensions: '' },
    )
    expect(result).toEqual({ ok: true, patch: { integration_secret_id: null } })
  })

  it('moves a model to Bedrock and removes its saved credential in one save', () => {
    const result = buildEditRoutingPatch(openAiRow, {
      litellmModel: BEDROCK_CHAT_ROUTE,
      integrationSecretId: NO_SAVED_CREDENTIAL,
      embeddingDimensions: '',
    })
    expect(result).toEqual({
      ok: true,
      patch: { integration_secret_id: null, litellm_model: BEDROCK_CHAT_ROUTE },
    })
  })

  it('does not remove the saved credential when the new route needs one', () => {
    const result = buildEditRoutingPatch(
      { ...openAiRow, litellm_model: BEDROCK_CHAT_ROUTE },
      { litellmModel: 'openai/gpt-5-mini', integrationSecretId: NO_SAVED_CREDENTIAL, embeddingDimensions: '' },
    )
    expect(result).toEqual({ ok: false, error: 'Choose an API credential.' })
  })

  it('does not remove the saved credential of a preset', () => {
    const result = buildEditRoutingPatch(
      { model_kind: 'generative', litellm_model: null, integration_secret_id: 3, config_json: null },
      { litellmModel: '', integrationSecretId: NO_SAVED_CREDENTIAL, embeddingDimensions: '' },
    )
    expect(result).toEqual({ ok: false, error: 'Choose an API credential.' })
  })

  it('sends a new route and a new credential when they change', () => {
    const result = buildEditRoutingPatch(openAiRow, {
      litellmModel: ' openai/gpt-5-mini ',
      integrationSecretId: '5',
      embeddingDimensions: '',
    })
    expect(result).toEqual({
      ok: true,
      patch: { litellm_model: 'openai/gpt-5-mini', integration_secret_id: 5 },
    })
  })

  it('sends nothing for an unchanged route and credential', () => {
    const result = buildEditRoutingPatch(openAiRow, {
      litellmModel: 'openai/gpt-5-nano',
      integrationSecretId: '3',
      embeddingDimensions: '',
    })
    expect(result).toEqual({ ok: true, patch: {} })
  })

  it('requires the routing string for a custom model', () => {
    const result = buildEditRoutingPatch(openAiRow, {
      litellmModel: '  ',
      integrationSecretId: '3',
      embeddingDimensions: '',
    })
    expect(result).toEqual({ ok: false, error: 'Model routing string is required for this model.' })
  })

  it('still requires a credential for a preset with none saved', () => {
    const result = buildEditRoutingPatch(
      { model_kind: 'generative', litellm_model: null, integration_secret_id: null, config_json: null },
      { litellmModel: '', integrationSecretId: '', embeddingDimensions: '' },
    )
    expect(result).toEqual({ ok: false, error: 'Choose an API credential.' })
  })
})

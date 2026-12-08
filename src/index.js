import { FileReader } from './reader.js'
import { FILE_TYPES, TENSOR_TYPES, VALUE_SIZES, VALUE_TYPES } from './types.js'

export { FILE_TYPES, TENSOR_TYPES, VALUE_TYPES }

const MAGIC = 0x46554747 // "GGUF", read little-endian

/**
 * Reads a GGUF file's header: its metadata, and (unless turned off) the list of tensors. Only the header is
 * read, a few megabytes at most, however big the model is.
 *
 * @param {string} path
 * @param {import('../index').PeekOptions} [options]
 * @returns {Promise<import('../index').GgufHeader>}
 */
export async function peek(path, options = {}) {
  const { tensors = true, arrayLimit = 1024, chunkSize = 1 << 20 } = options
  const r = await FileReader.open(path, chunkSize)
  try {
    const magic = await r.u32()
    if (magic !== MAGIC) throw new Error(`${path} isn't a GGUF file`)
    const version = await r.u32()
    if (version < 2) throw new Error(`GGUF version ${version} is too old to read (version 2 and up are supported)`)
    const tensorCount = Number(await r.u64())
    const kvCount = Number(await r.u64())

    /** @type {Record<string, unknown>} */
    const metadata = {}
    for (let i = 0; i < kvCount; i++) {
      const key = await r.str()
      metadata[key] = await value(r, await r.u32(), arrayLimit)
    }

    /** @type {import('../index').TensorInfo[]} */
    const list = []
    let parameterCount = 0
    if (tensors) {
      for (let i = 0; i < tensorCount; i++) {
        const name = await r.str()
        const dims = await r.u32()
        /** @type {number[]} */
        const shape = []
        for (let d = 0; d < dims; d++) shape.push(Number(await r.u64()))
        const type = await r.u32()
        const offset = Number(await r.u64())
        list.push({ name, shape, type: TENSOR_TYPES[type] ?? `type ${type}`, offset })
        parameterCount += shape.reduce((a, b) => a * b, 1)
      }
    }

    const alignment = typeof metadata['general.alignment'] === 'number' ? metadata['general.alignment'] : 32
    return {
      path,
      version,
      fileSize: r.size,
      tensorCount,
      metadata,
      tensors: tensors ? list : undefined,
      parameterCount: tensors ? parameterCount : undefined,
      dataOffset: tensors ? Math.ceil(r.offset / alignment) * alignment : undefined
    }
  } finally {
    await r.close()
  }
}

/** One metadata value. Long arrays (the tokenizer's vocabulary) are skipped over, and only their length is kept. */
async function value(r, type, arrayLimit) {
  switch (type) {
    case 0:
      return r.u8()
    case 1:
      return r.i8()
    case 2:
      return r.u16()
    case 3:
      return r.i16()
    case 4:
      return r.u32()
    case 5:
      return r.i32()
    case 6:
      return r.f32()
    case 7:
      return (await r.u8()) !== 0
    case 8:
      return r.str()
    case 9: {
      const of = await r.u32()
      const length = Number(await r.u64())
      if (length <= arrayLimit) {
        const items = []
        for (let i = 0; i < length; i++) items.push(await value(r, of, arrayLimit))
        return items
      }
      await skipArray(r, of, length)
      return { skipped: true, type: VALUE_TYPES[of] ?? `type ${of}`, length }
    }
    case 10:
      return r.u64()
    case 11:
      return r.i64()
    case 12:
      return r.f64()
    default:
      throw new Error(`Unknown GGUF value type ${type}`)
  }
}

async function skipArray(r, of, length) {
  if (VALUE_SIZES[of]) return r.skip(VALUE_SIZES[of] * length)
  for (let i = 0; i < length; i++) {
    if (of === 8) await r.skipStr()
    else if (of === 9) await skipArray(r, await r.u32(), Number(await r.u64()))
    else throw new Error(`Unknown GGUF value type ${of}`)
  }
}

/** The tensor type holding the most weights, for files that don't say how they were quantized. */
function mainType(tensors) {
  const weights = {}
  for (const t of tensors ?? []) {
    if (t.shape.length > 1) weights[t.type] = (weights[t.type] ?? 0) + t.shape.reduce((a, b) => a * b, 1)
  }
  return Object.entries(weights).sort((a, b) => b[1] - a[1])[0]?.[0]
}

/**
 * The details most people want, pulled out of the metadata: what the model is, how it was quantized, how big it is
 * and how long a chat it was trained for.
 *
 * @param {import('../index').GgufHeader} header
 * @returns {import('../index').ModelSummary}
 */
export function summarize(header) {
  const m = header.metadata
  const arch = typeof m['general.architecture'] === 'string' ? m['general.architecture'] : undefined
  const of = (key) => (arch ? m[`${arch}.${key}`] : undefined)
  const num = (v) => (typeof v === 'number' ? v : Array.isArray(v) && typeof v[0] === 'number' ? Math.max(...v) : undefined)
  const vocab = m['tokenizer.ggml.tokens']
  return {
    name: typeof m['general.name'] === 'string' ? m['general.name'] : undefined,
    architecture: arch,
    quantization: (typeof m['general.file_type'] === 'number' && FILE_TYPES[m['general.file_type']]) || mainType(header.tensors),
    parameters: header.parameterCount,
    contextLength: num(of('context_length')),
    layers: num(of('block_count')),
    embeddingSize: num(of('embedding_length')),
    attentionHeads: num(of('attention.head_count')),
    keyValueHeads: num(of('attention.head_count_kv')),
    experts: num(of('expert_count')),
    expertsUsed: num(of('expert_used_count')),
    lookAheadLayers: num(of('nextn_predict_layers')),
    vocabularySize: Array.isArray(vocab) ? vocab.length : vocab && typeof vocab === 'object' ? vocab.length : undefined,
    chatTemplate: typeof m['tokenizer.chat_template'] === 'string',
    splitCount: num(m['split.count']),
    fileSize: header.fileSize
  }
}

/** 4_022_468_096 as "4.0B", the way model sizes are usually written. */
export function formatParameters(n) {
  if (typeof n !== 'number' || !Number.isFinite(n)) return ''
  if (n >= 1e9) return `${(n / 1e9).toFixed(n >= 1e11 ? 0 : 1)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(0)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`
  return `${n}`
}

import assert from 'node:assert/strict'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { after, before, test } from 'node:test'
import { formatParameters, peek, summarize } from '../src/index.js'

/** Writes a small but real GGUF header, the way llama.cpp lays one out. */
function gguf({ kv, tensors }) {
  const parts = []
  const u32 = (n) => {
    const b = Buffer.alloc(4)
    b.writeUInt32LE(n)
    parts.push(b)
  }
  const u64 = (n) => {
    const b = Buffer.alloc(8)
    b.writeBigUInt64LE(BigInt(n))
    parts.push(b)
  }
  const str = (s) => {
    const bytes = Buffer.from(s, 'utf8')
    u64(bytes.length)
    parts.push(bytes)
  }
  const f32 = (n) => {
    const b = Buffer.alloc(4)
    b.writeFloatLE(n)
    parts.push(b)
  }
  u32(0x46554747)
  u32(3)
  u64(tensors.length)
  u64(kv.length)
  for (const [key, type, v] of kv) {
    str(key)
    u32(type)
    if (type === 4) u32(v)
    else if (type === 6) f32(v)
    else if (type === 8) str(v)
    else if (type === 7) parts.push(Buffer.from([v ? 1 : 0]))
    else if (type === 9) {
      u32(v.of)
      u64(v.items.length)
      for (const item of v.items) v.of === 8 ? str(item) : v.of === 6 ? f32(item) : u32(item)
    }
  }
  for (const t of tensors) {
    str(t.name)
    u32(t.shape.length)
    for (const d of t.shape) u64(d)
    u32(t.type)
    u64(t.offset)
  }
  return Buffer.concat(parts)
}

let dir
let file
const words = Array.from({ length: 3000 }, (_, i) => `token${i}`)

before(async () => {
  dir = await mkdtemp(path.join(tmpdir(), 'gguf-peek-'))
  file = path.join(dir, 'tiny.gguf')
  await writeFile(
    file,
    gguf({
      kv: [
        ['general.architecture', 8, 'llama'],
        ['general.name', 8, 'Tiny Llama'],
        ['general.file_type', 4, 15],
        ['llama.context_length', 4, 8192],
        ['llama.block_count', 4, 2],
        ['llama.embedding_length', 4, 64],
        ['llama.attention.head_count', 4, 8],
        ['llama.attention.head_count_kv', 4, 2],
        ['llama.rope.freq_base', 6, 10000],
        ['tokenizer.ggml.tokens', 9, { of: 8, items: words }],
        ['tokenizer.ggml.scores', 9, { of: 6, items: words.map(() => 0.5) }],
        ['tokenizer.chat_template', 8, '{{ messages }}'],
        ['general.tags', 9, { of: 8, items: ['chat', 'tiny'] }],
        ['tokenizer.ggml.add_bos_token', 7, true]
      ],
      tensors: [
        { name: 'token_embd.weight', shape: [64, 3000], type: 12, offset: 0 },
        { name: 'blk.0.attn_q.weight', shape: [64, 64], type: 1, offset: 108000 },
        { name: 'output_norm.weight', shape: [64], type: 0, offset: 116192 }
      ]
    })
  )
})

after(() => rm(dir, { recursive: true, force: true }))

test('reads the metadata, skipping long arrays', async () => {
  const h = await peek(file, { chunkSize: 64 })
  assert.equal(h.version, 3)
  assert.equal(h.tensorCount, 3)
  assert.equal(h.metadata['general.name'], 'Tiny Llama')
  assert.equal(h.metadata['llama.rope.freq_base'], 10000)
  assert.equal(h.metadata['tokenizer.ggml.add_bos_token'], true)
  assert.deepEqual(h.metadata['general.tags'], ['chat', 'tiny'])
  assert.deepEqual(h.metadata['tokenizer.ggml.tokens'], { skipped: true, type: 'string', length: 3000 })
  assert.deepEqual(h.metadata['tokenizer.ggml.scores'], { skipped: true, type: 'float32', length: 3000 })
})

test('lists the tensors and counts the parameters', async () => {
  const h = await peek(file)
  assert.deepEqual(
    h.tensors?.map((t) => [t.name, t.type, t.shape.join('x')]),
    [
      ['token_embd.weight', 'Q4_K', '64x3000'],
      ['blk.0.attn_q.weight', 'F16', '64x64'],
      ['output_norm.weight', 'F32', '64']
    ]
  )
  assert.equal(h.parameterCount, 64 * 3000 + 64 * 64 + 64)
  assert.equal(h.dataOffset % 32, 0)
})

test('sums up the model', async () => {
  const s = summarize(await peek(file))
  assert.equal(s.name, 'Tiny Llama')
  assert.equal(s.architecture, 'llama')
  assert.equal(s.quantization, 'Q4_K_M')
  assert.equal(s.contextLength, 8192)
  assert.equal(s.layers, 2)
  assert.equal(s.keyValueHeads, 2)
  assert.equal(s.vocabularySize, 3000)
  assert.equal(s.chatTemplate, true)
  assert.equal(formatParameters(4_022_468_096), '4.0B')
  assert.equal(formatParameters(354_000_000), '354M')
  assert.equal(formatParameters(983_040), '983K')
  assert.equal(formatParameters(256), '256')
})

test('works out the quantization when the file leaves it out', async () => {
  const bare = path.join(dir, 'bare.gguf')
  await writeFile(
    bare,
    gguf({
      kv: [['general.architecture', 8, 'llama']],
      tensors: [
        { name: 'token_embd.weight', shape: [64, 3000], type: 14, offset: 0 },
        { name: 'blk.0.attn_q.weight', shape: [64, 64], type: 8, offset: 160000 },
        { name: 'output_norm.weight', shape: [64], type: 0, offset: 165000 }
      ]
    })
  )
  assert.equal(summarize(await peek(bare)).quantization, 'Q6_K')
})

test('reads only the metadata when asked', async () => {
  const h = await peek(file, { tensors: false })
  assert.equal(h.tensors, undefined)
  assert.equal(h.metadata['general.architecture'], 'llama')
})

test('turns down files that are not GGUF, and files cut short', async () => {
  const other = path.join(dir, 'not.gguf')
  await writeFile(other, 'hello there, this is text')
  await assert.rejects(peek(other), /isn't a GGUF file/)
  const cut = path.join(dir, 'cut.gguf')
  const whole = gguf({ kv: [['general.name', 8, 'Cut short']], tensors: [] })
  await writeFile(cut, whole.subarray(0, whole.length - 4))
  await assert.rejects(peek(cut), /ends early/)
})

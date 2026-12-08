// Prints what a model is, without loading it:  node examples/summary.js path/to/model.gguf
import { formatParameters, peek, summarize } from '../src/index.js'

const file = process.argv[2]
if (!file) {
  console.error('Usage: node examples/summary.js <model.gguf>')
  process.exit(1)
}

const started = performance.now()
const header = await peek(file)
const s = summarize(header)
const gb = (n) => `${(n / 1024 ** 3).toFixed(2)} GB`

const rows = [
  ['Architecture', s.architecture],
  ['Quantization', s.quantization],
  ['Parameters', formatParameters(s.parameters)],
  ['Context length', s.contextLength?.toLocaleString()],
  ['Layers', s.layers],
  ['Attention heads', s.attentionHeads && `${s.attentionHeads} (${s.keyValueHeads ?? s.attentionHeads} for keys and values)`],
  ['Experts', s.experts && `${s.expertsUsed} of ${s.experts} per token`],
  ['Look-ahead layers', s.lookAheadLayers],
  ['Vocabulary', s.vocabularySize?.toLocaleString()],
  ['Chat template', s.chatTemplate ? 'Yes' : 'No'],
  ['File size', gb(s.fileSize)]
].filter(([, v]) => v !== undefined && v !== '' && v !== 0)

console.log(`\n  ${s.name ?? file}\n`)
for (const [label, v] of rows) console.log(`  ${label.padEnd(18)} ${v}`)
console.log(`\n  Read in ${Math.round(performance.now() - started)} ms\n`)

// Shows how a model's weights are stored, by tensor type:  node examples/tensors.js path/to/model.gguf
import { formatParameters, peek } from '../src/index.js'

const file = process.argv[2]
if (!file) {
  console.error('Usage: node examples/tensors.js <model.gguf>')
  process.exit(1)
}

const { tensors = [], parameterCount = 0 } = await peek(file)
const byType = new Map()
for (const t of tensors) {
  const row = byType.get(t.type) ?? { tensors: 0, weights: 0 }
  row.tensors++
  row.weights += t.shape.reduce((a, b) => a * b, 1)
  byType.set(t.type, row)
}

console.log(`\n  ${'Type'.padEnd(8)}${'Tensors'.padStart(9)}${'Weights'.padStart(10)}   Share`)
for (const [type, row] of [...byType].sort((a, b) => b[1].weights - a[1].weights)) {
  const share = `${((row.weights / parameterCount) * 100).toFixed(1)}%`
  console.log(`  ${type.padEnd(8)}${String(row.tensors).padStart(9)}${formatParameters(row.weights).padStart(10)}   ${share.padStart(6)}`)
}
console.log(`\n  ${tensors.length} tensors, ${formatParameters(parameterCount)} weights\n`)

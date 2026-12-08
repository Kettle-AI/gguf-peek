<p align="center">
  <img src="assets/kettle.svg" width="72" height="72" alt="Kettle">
</p>

<h1 align="center">gguf-peek</h1>

<p align="center">
  See what's inside a GGUF model without loading it.<br>
  Architecture, quantization, context length, layers and every tensor, read straight from the file's header.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/node-%E2%89%A5%2022-11F691?style=flat-square&labelColor=141415" alt="Node 22 or newer">
  <img src="https://img.shields.io/badge/dependencies-none-11F691?style=flat-square&labelColor=141415" alt="No dependencies">
  <img src="https://img.shields.io/badge/types-included-11F691?style=flat-square&labelColor=141415" alt="TypeScript types included">
  <img src="https://img.shields.io/badge/license-MIT-11F691?style=flat-square&labelColor=141415" alt="MIT licence">
</p>

<p align="center">
  <a href="#usage">Usage</a> · <a href="#api">API</a> · <a href="#how-it-works">How it works</a> · <a href="#whats-in-the-repo">What's in the repo</a>
</p>

<br>

## What it is

GGUF is the file format llama.cpp runs models from, and so do the apps built on it, like LM Studio, Ollama, Jan and Kettle. Everything about a model is written at the start of its file: what kind of model it is, how it was quantized, how long a chat it can hold, its tokenizer, and where each tensor's weights are. The weights come after that, and they're nearly all of the file.

gguf-peek reads that header and stops. On a 9.11 GB Gemma 4 12B file the header is about 15 MB, and the 9 GB of weights after it are never touched.

It comes from the GGUF reader in [Kettle](https://github.com/Kettle-AI), which reads the start of a model's file to check what it is before Kettle downloads or imports it. Here it's a small module of its own, about 400 lines of plain JavaScript.

- **Header only.** Reads 1 MB at a time and seeks past anything it doesn't need, so memory use stays flat however big the model is.
- **Skips the bulk.** Arrays longer than 1,024 items, like a 262,144-word vocabulary, are passed over without being decoded. Their type and length are kept.
- **Complete.** Every value type in GGUF versions 2 and 3, and names for every llama.cpp quantization and ggml tensor type, from F32 to MXFP4.
- **Summaries.** `summarize()` pulls out the fields most people want and looks up architecture-specific keys for you, so `gemma4.context_length` and `llama.context_length` both come back as `contextLength`.
- **Clear errors.** A file that isn't GGUF, or a download that stopped part way, says so instead of returning nonsense.
- **No dependencies.** Plain ESM with TypeScript types. Nothing to build.

## Usage

Needs Node.js 22 or newer. Copy `src` into your project, or add it from GitHub:

```sh
npm install github:Kettle-AI/gguf-peek
```

```js
import { peek, summarize, formatParameters } from 'gguf-peek'

const header = await peek('gemma-4-12b-it-Q6_K.gguf')
const model = summarize(header)

model.architecture                 // 'gemma4'
model.quantization                 // 'Q6_K'
formatParameters(model.parameters) // '11.9B'
model.contextLength                // 262144
model.layers                       // 48
```

### Try it on your own models

```sh
node examples/summary.js "C:\Users\you\models\gemma-4-12b-it-Q6_K.gguf"
```

```text
  Gemma-4-12B-It

  Architecture       gemma4
  Quantization       Q6_K
  Parameters         11.9B
  Context length     262,144
  Layers             48
  Attention heads    16 (8 for keys and values)
  Vocabulary         262,144
  Chat template      Yes
  File size          9.11 GB

  Read in 231 ms
```

### Read any key

Every key is there as the file names it:

```js
header.metadata['general.name']            // 'Gemma-4-12B-It'
header.metadata['tokenizer.chat_template'] // the model's Jinja chat template
header.metadata['tokenizer.ggml.tokens']   // { skipped: true, type: 'string', length: 262144 }
```

Pass a higher `arrayLimit` to read long arrays in full.

### Tensors

```js
for (const t of header.tensors.slice(0, 3)) console.log(t.name, t.type, t.shape.join(' × '))
// output_norm.weight F32 3840
// rope_freqs.weight F32 256
// token_embd.weight Q6_K 3840 × 262144
```

A quantization name like Q4_K_M stands for a mix of tensor types. `examples/tensors.js` adds them up. Here it is on the Q4_K_M file of a Qwen4 35B A3B variant, where the one big Q5_0 tensor is the model's n-gram lookup table:

```text
  Type      Tensors   Weights   Share
  Q4_K          455     28.7B    51.7%
  Q5_0            1     20.5B    36.9%
  Q6_K           81      6.3B    11.3%
  F32           324       23M     0.0%
  BF16           20       13M     0.0%
  F16             1       33K     0.0%

  882 tensors, 55.5B weights
```

### Just the metadata

```js
const header = await peek(file, { tensors: false })
```

Stops before the tensor list. `tensors`, `parameterCount` and `dataOffset` are left out.

## API

### `peek(path, options?)`

Reads a file's header. Resolves to:

| Field | What it is |
| --- | --- |
| `version` | The GGUF version, 2 or 3 |
| `metadata` | Every key and its value. Long arrays come back as `{ skipped, type, length }` |
| `tensors` | `{ name, shape, type, offset }` for each tensor, in file order |
| `tensorCount` | How many tensors the file holds |
| `parameterCount` | Every tensor's shape multiplied out and added up |
| `dataOffset` | The byte where the weights start |
| `fileSize` | The file's size in bytes |
| `path` | The path you passed in |

| Option | Default | What it does |
| --- | --- | --- |
| `tensors` | `true` | Read the tensor list after the metadata |
| `arrayLimit` | `1024` | Arrays longer than this are skipped |
| `chunkSize` | `1048576` | Bytes read from disk at a time |

Numbers stay exact: 64-bit values past 2<sup>53</sup> come back as a `BigInt`.

### `summarize(header)`

| Field | From |
| --- | --- |
| `name`, `architecture` | `general.name`, `general.architecture` |
| `quantization` | `general.file_type`, or the tensor type holding the most weights when a file leaves it out |
| `parameters` | The tensor shapes |
| `contextLength`, `layers`, `embeddingSize` | `<arch>.context_length`, `.block_count`, `.embedding_length` |
| `attentionHeads`, `keyValueHeads` | `<arch>.attention.head_count`, `.head_count_kv` |
| `experts`, `expertsUsed` | `<arch>.expert_count`, `.expert_used_count`, for mixture-of-experts models |
| `lookAheadLayers` | `<arch>.nextn_predict_layers`, for models that draft more than one token at a time |
| `vocabularySize` | The length of `tokenizer.ggml.tokens` |
| `chatTemplate` | Whether the file carries a chat template |
| `splitCount` | `split.count`, on the first file of a model split into parts |
| `fileSize` | The file |

Anything a file doesn't have is `undefined`. Values some models store per layer, like `head_count_kv` on Gemma, are given as the largest.

### `formatParameters(n)`

Writes a count the way model sizes are written: `11_946_000_000` as `'11.9B'`, `983_040` as `'983K'`.

### `FILE_TYPES`, `TENSOR_TYPES`, `VALUE_TYPES`

The number-to-name tables from `llama.h`, `ggml.h` and the GGUF spec, if you're reading keys yourself.

## How it works

A GGUF file is laid out in five parts, all little-endian:

```text
┌─────────────────────────────────────────────┐
│ "GGUF" · version · tensor count · key count │   24 bytes
├─────────────────────────────────────────────┤
│ metadata: key, type, value, key, type…      │   most of the header
├─────────────────────────────────────────────┤
│ tensor info: name, shape, type, offset…     │
├─────────────────────────────────────────────┤
│ padding up to general.alignment             │
├─────────────────────────────────────────────┤
│ tensor data                                 │   the weights, never read
└─────────────────────────────────────────────┘
```

1. **Open.** `src/reader.js` reads the file 1 MB at a time into a buffer, and only reads more when a value runs past the end of what it has.
2. **Check.** The first four bytes have to spell `GGUF` and the version has to be 2 or newer. Then come the two counts, each 64-bit.
3. **Metadata.** Each key is a string, a type code and a value. Strings are a 64-bit length and UTF-8 text. Arrays start with their item type and length, so a long one can be stepped over: numbers by seeking straight past them, strings by reading each length and seeking past its text. A 262,144-word vocabulary goes by without one word being decoded.
4. **Tensors.** Each one is a name, a dimension count, the dimensions, a type code and an offset into the data section. The dimensions are multiplied out for the parameter count.
5. **Stop.** The position is rounded up to `general.alignment` (32 when a file doesn't set it). That's where the weights start, and where reading ends.

## What's in the repo

| File | What it does |
| --- | --- |
| `src/index.js` | `peek()`, `summarize()` and `formatParameters()`: walks the header and pulls out the useful fields |
| `src/reader.js` | A chunked file reader with little-endian numbers, strings and seeking |
| `src/types.js` | Names for GGUF value types, ggml tensor types and llama.cpp quantizations |
| `index.d.ts` | TypeScript types for all of it |
| `examples/summary.js` | Prints a model's summary |
| `examples/tensors.js` | Adds up a model's weights by tensor type |
| `tests/peek.test.js` | Writes small GGUF files byte by byte, then reads them back |

## Development

```sh
npm test
```

Runs Node's own test runner. The tests write real GGUF headers to a temp folder (strings, numbers, booleans, arrays, a 3,000-word vocabulary and a tensor list), so there's no model to download. They check reading with a 64-byte buffer too, so values that cross a refill are covered.

## Related

[llama-server-node](https://github.com/Kettle-AI/llama-server-node) starts llama.cpp's server from Node.js. Read a model's context length with gguf-peek first, then start it with a context size that fits.

## Licence

MIT. Made for [Kettle](https://github.com/Kettle-AI), local AI made easy.

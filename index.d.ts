export interface PeekOptions {
  /** Read the tensor list after the metadata, and count the parameters. Default true. */
  tensors?: boolean
  /** Arrays longer than this are skipped and reported by length only. Default 1024. */
  arrayLimit?: number
  /** Bytes read from disk at a time. Default 1 MiB. */
  chunkSize?: number
}

/** A long array that was skipped over rather than read, like a tokenizer's vocabulary. */
export interface SkippedArray {
  skipped: true
  type: string
  length: number
}

export type MetadataValue = number | bigint | boolean | string | SkippedArray | MetadataValue[]

export interface TensorInfo {
  name: string
  shape: number[]
  /** How the tensor is stored, like "Q4_K" or "F16". */
  type: string
  /** Where its data starts, from the start of the data section. */
  offset: number
}

export interface GgufHeader {
  path: string
  version: number
  fileSize: number
  tensorCount: number
  metadata: Record<string, MetadataValue>
  tensors?: TensorInfo[]
  parameterCount?: number
  /** Where the tensor data starts in the file. */
  dataOffset?: number
}

export interface ModelSummary {
  name?: string
  architecture?: string
  /** From general.file_type, or the most common tensor type when a file leaves that out. */
  quantization?: string
  parameters?: number
  contextLength?: number
  layers?: number
  embeddingSize?: number
  attentionHeads?: number
  keyValueHeads?: number
  experts?: number
  expertsUsed?: number
  /** Multi-token prediction layers, which some models ship for faster drafting. */
  lookAheadLayers?: number
  vocabularySize?: number
  chatTemplate: boolean
  /** Set on the first file of a model split into several parts. */
  splitCount?: number
  fileSize: number
}

export function peek(path: string, options?: PeekOptions): Promise<GgufHeader>
export function summarize(header: GgufHeader): ModelSummary
export function formatParameters(n: number | undefined): string

export const VALUE_TYPES: Readonly<Record<number, string>>
export const TENSOR_TYPES: Readonly<Record<number, string>>
export const FILE_TYPES: Readonly<Record<number, string>>

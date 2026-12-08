import { open } from 'node:fs/promises'

/**
 * Reads a file front to back in chunks, so a header can be parsed without holding the file in memory.
 * GGUF is little-endian throughout.
 */
export class FileReader {
  /** @param {import('node:fs/promises').FileHandle} handle @param {number} size @param {number} chunk */
  constructor(handle, size, chunk) {
    this.handle = handle
    this.size = size
    this.chunk = chunk
    this.buf = Buffer.alloc(0)
    this.base = 0
    this.pos = 0
    this.decoder = new TextDecoder()
  }

  /** @param {string} path @param {number} [chunk] */
  static async open(path, chunk = 1 << 20) {
    const handle = await open(path, 'r')
    try {
      const { size } = await handle.stat()
      return new FileReader(handle, size, chunk)
    } catch (e) {
      await handle.close()
      throw e
    }
  }

  get offset() {
    return this.base + this.pos
  }

  async close() {
    await this.handle.close()
  }

  /** Makes sure the next `n` bytes are in memory. */
  async need(n) {
    if (this.pos + n <= this.buf.length) return
    const rest = this.buf.subarray(this.pos)
    const from = this.base + this.buf.length
    const want = Math.max(n - rest.length, this.chunk)
    const fresh = Buffer.alloc(Math.min(want, Math.max(0, this.size - from)))
    const { bytesRead } = fresh.length ? await this.handle.read(fresh, 0, fresh.length, from) : { bytesRead: 0 }
    this.buf = Buffer.concat([rest, fresh.subarray(0, bytesRead)])
    this.base += this.pos
    this.pos = 0
    if (this.buf.length < n) throw new RangeError(`The file ends early, at byte ${this.base + this.buf.length}`)
  }

  /** Moves past `n` bytes without reading them. */
  async skip(n) {
    if (this.pos + n <= this.buf.length) {
      this.pos += n
      return
    }
    const to = this.offset + n
    if (to > this.size) throw new RangeError(`The file ends early, at byte ${this.size}`)
    this.base = to
    this.buf = Buffer.alloc(0)
    this.pos = 0
  }

  async u8() {
    await this.need(1)
    return this.buf.readUInt8(this.pos++)
  }

  async i8() {
    await this.need(1)
    return this.buf.readInt8(this.pos++)
  }

  async u16() {
    await this.need(2)
    const v = this.buf.readUInt16LE(this.pos)
    this.pos += 2
    return v
  }

  async i16() {
    await this.need(2)
    const v = this.buf.readInt16LE(this.pos)
    this.pos += 2
    return v
  }

  async u32() {
    await this.need(4)
    const v = this.buf.readUInt32LE(this.pos)
    this.pos += 4
    return v
  }

  async i32() {
    await this.need(4)
    const v = this.buf.readInt32LE(this.pos)
    this.pos += 4
    return v
  }

  async f32() {
    await this.need(4)
    const v = this.buf.readFloatLE(this.pos)
    this.pos += 4
    return v
  }

  async f64() {
    await this.need(8)
    const v = this.buf.readDoubleLE(this.pos)
    this.pos += 8
    return v
  }

  /** A 64-bit count or size. Numbers past 2^53 stay exact as a BigInt. */
  async u64() {
    await this.need(8)
    const v = this.buf.readBigUInt64LE(this.pos)
    this.pos += 8
    return v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v
  }

  async i64() {
    await this.need(8)
    const v = this.buf.readBigInt64LE(this.pos)
    this.pos += 8
    return v >= BigInt(Number.MIN_SAFE_INTEGER) && v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v
  }

  async skipStr() {
    await this.skip(Number(await this.u64()))
  }

  /** A string: a 64-bit byte length, then UTF-8. */
  async str() {
    const len = Number(await this.u64())
    await this.need(len)
    const s = this.decoder.decode(this.buf.subarray(this.pos, this.pos + len))
    this.pos += len
    return s
  }
}

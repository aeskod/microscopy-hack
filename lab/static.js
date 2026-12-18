// Two printable characters hold 15 bits. The alphabet avoids '<', controls
// and bytes with different meanings in Latin-1 and Windows-1252.
function digit(code) {
  if (code >= 160 && code <= 247) return code - 160 + 94;
  if (code >= 32 && code <= 126 && code !== 60) return code - (code > 60 ? 33 : 32);
  throw Error("Invalid character in compact lab data");
}

export function decodeCompact(text, length) {
  const bytes = new Uint8Array(length);
  let bits = 0, count = 0, offset = 0;
  for (let i = 0; i < text.length; i += 2) {
    bits = (bits << 15) | (digit(text.charCodeAt(i)) * 182 + digit(text.charCodeAt(i + 1)));
    count += 15;
    while (count >= 8 && offset < length) {
      count -= 8;
      bytes[offset++] = bits >>> count;
    }
  }
  return bytes;
}

// The online build fetches only the requested files. The offline copy embeds them.
async function unpack(name) {
  const embedded = document.getElementById("data-" + name);
  let stream;
  if (embedded) {
    const bytes = embedded.dataset?.length
      ? decodeCompact(embedded.textContent, Number(embedded.dataset.length))
      : Uint8Array.from(atob(embedded.textContent), c => c.charCodeAt(0));
    stream = new Blob([bytes]).stream();
  } else {
    const response = await fetch("./" + encodeURIComponent(name) + ".bin");
    if (!response.ok) throw Error(response.status);
    stream = response.body;
  }
  return new Response(stream.pipeThrough(new DecompressionStream("gzip")));
}

// Each column starts a new pair of modular sums. Two high nibbles share a byte.
function decode12(view, height) {
  const count = view.getUint32(4, true);
  const size = count * height;
  const start = 8 + 16 * count;
  if (view.byteLength !== start + size + Math.ceil(size / 2)) throw Error("Invalid 12-bit data");
  const result = new Float64Array(size);
  for (let i = 0; i < count; i++) {
    const low = view.getFloat64(8 + i * 8, true);
    const high = view.getFloat64(8 + (count + i) * 8, true);
    let delta = 0, code = 0;
    for (let y = 0; y < height; y++) {
      const j = i * height + y;
      const pair = view.getUint8(start + size + (j >> 1));
      const top = j % 2 ? pair >> 4 : pair & 15;
      delta = (delta + (top << 8) + view.getUint8(start + j)) & 4095;
      code = (code + delta) & 4095;
      result[j] = code === 4095 ? high : low + (high - low) * (code / 4095) ** 2;
    }
  }
  return result;
}

// Inverse of pack_bank. Only integer bit patterns are differenced.
export function decodeBank(buffer, height) {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  if (view.getUint32(0) === 0x4c414251) return decode12(view, height); // LABQ
  const count = view.getUint32(0, true);
  const compact = bytes.subarray(4, 4 + count);
  const shortSize = compact.reduce((n, flag) => n + flag, 0) * height;
  const fullSize = count * height - shortSize;
  const start = 4 + count;
  const fullStart = start + 4 * shortSize;
  if (fullStart + 8 * fullSize !== bytes.length) throw Error("Invalid spectrum bank");

  const scratch = new DataView(new ArrayBuffer(8));
  const result = new Float64Array(count * height);
  let short = 0, full = 0;
  for (let i = 0; i < count; i++) {
    let delta = 0, bits = 0;
    for (let y = 0; y < height; y++) {
      if (compact[i]) {
        for (let b = 0; b < 4; b++) scratch.setUint8(b, bytes[start + b * shortSize + short]);
        delta = (delta + scratch.getUint32(0, true)) >>> 0;
        bits = (bits + delta) >>> 0;
        scratch.setUint32(0, bits, true);
        result[i * height + y] = scratch.getFloat32(0, true) + 1;
        short++;
      } else {
        for (let b = 0; b < 8; b++) scratch.setUint8(b, bytes[fullStart + b * fullSize + full]);
        result[i * height + y] = scratch.getFloat64(0, true);
        full++;
      }
    }
  }
  return result;
}

const references = new Map();

export async function request(path) {
  if (path === "/samples" || path === "/wong") return (await unpack(path.slice(1))).json();
  const [, , sample, encoded] = path.split("/");
  if (!encoded) {
    const {comparison, refs} = await (await unpack(sample)).json();
    references.set(sample, {refs, height: comparison.bias.length});
    comparison.models ??= await request(path + "/" + encodeURIComponent(comparison.candidates[0].name));
    return comparison;
  }

  const name = decodeURIComponent(encoded);
  const {refs, height} = references.get(sample);
  const bank = decodeBank(await (await unpack(name)).arrayBuffer(), height);
  const models = {};
  for (const [method, columns] of Object.entries(refs[name])) {
    models[method] = Array.from({length: height}, (_, y) =>
      columns.map(index => bank[index * height + y]));
  }
  return models;
}

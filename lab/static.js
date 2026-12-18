// The online build fetches only the requested files. The offline copy embeds them.
async function unpack(name) {
  const embedded = document.getElementById("data-" + name);
  let stream;
  if (embedded) {
    const bytes = Uint8Array.from(atob(embedded.textContent), c => c.charCodeAt(0));
    stream = new Blob([bytes]).stream();
  } else {
    const response = await fetch("./" + encodeURIComponent(name) + ".bin");
    if (!response.ok) throw Error(response.status);
    stream = response.body;
  }
  return new Response(stream.pipeThrough(new DecompressionStream("gzip")));
}

const references = new Map();

export async function request(path) {
  if (path === "/samples" || path === "/wong") return (await unpack(path.slice(1))).json();
  const [, , sample, encoded] = path.split("/");
  if (!encoded) {
    const {comparison, refs} = await (await unpack(sample)).json();
    references.set(sample, {refs, height: comparison.bias.length});
    return comparison;
  }

  const name = decodeURIComponent(encoded);
  const {refs, height} = references.get(sample);
  const bank = new DataView(await (await unpack(name)).arrayBuffer());
  const models = {};
  for (const [method, columns] of Object.entries(refs[name])) {
    models[method] = Array.from({length: height}, (_, y) =>
      columns.map(index => bank.getFloat64((index * height + y) * 8, true)));
  }
  return models;
}

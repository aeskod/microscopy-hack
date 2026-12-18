// Sampled from the paper's Matplotlib magma and RdBu_r colour maps.
const magma = ["#000004","#0a0822","#1d1147","#36106b","#51127c","#6a1c81","#832681","#9c2e7f","#b73779","#d0416f","#e75263","#f56b5c","#fc8961","#fea772","#fec488","#fde2a3","#fcfdbf"];
const diverging = ["#053061","#175290","#2a71b2","#3f8ec0","#6bacd1","#9bc9e0","#c2ddec","#e0ecf3","#f7f6f6","#fbe5d8","#fbccb4","#f5aa89","#e48066","#d05548","#ba2832","#930e26","#67001f"];
const ink = "#17293d", red = "#b54227", slate = "#4c6076";
export const fmt = (n, digits = 0) => n.toFixed(digits).replace("-", "−");
export const signed = (n, digits = 0) => (n > 0 ? "+" : "") + fmt(n, digits);
export const columnAt = (map, col) => map.map(row => row[col]);
const percent = fraction => 100 * fraction + "%";

function scaleFor(real, delta) {
  const levels = delta ? (real ? [-28,-14,0,14,28] : [-6,-3,0,3,6])
    : (real ? [0,4,10,20,37] : [0,1,4,10,20]);
  const palette = delta ? diverging : magma;
  const colors = palette.map(hex => hex.match(/\w\w/g).map(s => parseInt(s,16)));
  const label = delta ? (real ? "Δ (nS)" : "Δ (norm.)") : (real ? "dI/dV (nS)" : "dI/dV ÷ column mean");
  const position = v => delta ? .5 + .5*v/levels.at(-1) : Math.sqrt(Math.max(0,v)/levels.at(-1));
  return {levels, palette, colors, label, position};
}

function paint(canvas, grid, {colors, position}) {
  canvas.width = grid[0].length;
  canvas.height = grid.length;
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(canvas.width, canvas.height);
  let offset = 0;
  for (let y = grid.length - 1; y >= 0; y--) {
    for (const value of grid[y]) {
      const t = Math.max(0, Math.min(position(value), 1)) * (colors.length - 1);
      const i = Math.min(Math.floor(t), colors.length - 2);
      for (let c = 0; c < 3; c++) {
        image.data[offset++] = colors[i][c] + (t-i)*(colors[i+1][c]-colors[i][c]);
      }
      image.data[offset++] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
}

// Use cell centres, including the half-cell margins of the actual sample grid.
function axis(container, axis, values, ticks) {
  const step = (values.at(-1)-values[0]) / (values.length-1);
  for (const v of ticks) {
    const fraction = ((v-values[0])/step + .5)/values.length;
    const tick = document.createElement("span");
    tick.className = axis;
    tick.textContent = fmt(v);
    if (axis === "x") tick.style.left = percent(fraction);
    else tick.style.top = percent(1-fraction);
    container.append(tick);
  }
}

export function createMap(index, pickColumn, stepColumn) {
  const article = document.getElementById("map").content.firstElementChild.cloneNode(true);
  const maps = document.getElementById("maps");
  maps.append(article);
  const get = selector => article.querySelector(selector);
  const canvas = get("canvas"), button = get(".expand");
  get(".letter").textContent = ["(a)", "(b)", "(c)"][index];
  let values, scale, title;

  function zoom(active) {
    article.classList.toggle("active",active);
    maps.classList.toggle("zoom",active);
    button.setAttribute("aria-pressed",active);
    button.textContent = active ? "Restore" : "Expand";
    button.title = active ? "Restore all maps" : "Expand map";
    button.setAttribute("aria-label",button.title + " · " + title);
  }
  button.onclick = () => zoom(!article.classList.contains("active"));
  function pick(event) {
    const rect = canvas.getBoundingClientRect();
    pickColumn(Math.floor((event.clientX - rect.left) / rect.width * values.length));
  }
  canvas.onpointerdown = event => {
    canvas.setPointerCapture(event.pointerId);
    pick(event);
  };
  canvas.onpointermove = event => {
    if (canvas.hasPointerCapture(event.pointerId)) pick(event);
  };
  canvas.onkeydown = event => {
    if (["ArrowLeft","ArrowRight","Home","End"].includes(event.key)) {
      event.preventDefault();
      if (event.key === "Home") pickColumn(0);
      else if (event.key === "End") pickColumn(values.length-1);
      else stepColumn(event.key === "ArrowLeft" ? -1 : 1);
    }
  };

  function setup(data) {
    const real = Boolean(data.nu);
    values = data.nu || data.gate;
    zoom(false);
    const ticks = get(".ticks");
    ticks.replaceChildren();
    axis(ticks, "x", values, real ? [-3,-2,-1,0,1,2,3] : [-30,-15,0,15,30]);
    axis(ticks, "y", data.bias, real ? [-30,-15,0,15,30] : [-60,-30,0,30,60]);
    get(".xlabel").textContent = real ? "Nominal filling ν" : "Gate voltage (V)";
    canvas.setAttribute("aria-valuemin",values[0]);
    canvas.setAttribute("aria-valuemax",values.at(-1));
    scale = scaleFor(real,index === 2);
    get(".scale span").textContent = scale.label;
    const bar = get(".scale div");
    bar.style.background = `linear-gradient(90deg,${scale.palette})`;
    bar.replaceChildren();
    for (const v of scale.levels) {
      const tick = document.createElement("b");
      tick.textContent = fmt(v);
      tick.style.left = percent(scale.position(v));
      bar.append(tick);
    }
    const box = get(".box");
    box.hidden = !(real && index === 2);
    if (!box.hidden) box.style.width = percent(values.filter(v => v <= -2.5).length / values.length);
  }
  function draw(label, grid) {
    title = label;
    get(".map-title").textContent = label;
    canvas.setAttribute("aria-label",label + ", spectral cut");
    button.setAttribute("aria-label",button.title + " · " + title);
    paint(canvas,grid,scale);
  }
  function move(col, text) {
    get("i").style.left = percent((col+.5)/values.length);
    canvas.setAttribute("aria-valuenow",values[col]);
    canvas.setAttribute("aria-valuetext",text);
  }
  return {setup, draw, move, zoom};
}

function traces(data, model, col) {
  const obs = columnAt(data.observed,col);
  if (data.nu) return [
    {label:"Measured", values:obs, color:ink},
    {label:"IPT fit", values:columnAt(model,col), color:red, style:"dash"},
  ];
  return [
    {label:"Input", values:obs, color:ink, style:"dot"},
    {label:"Baseline", values:columnAt(model.baseline,col), color:slate, style:"dash"},
    {label:"Probe", values:columnAt(model.probe,col), color:red},
  ];
}

function spectrum(id, bias, series, real, pair = false) {
  const canvas = document.getElementById(id + "Chart");
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const ctx = canvas.getContext("2d");
  canvas.width = Math.round(w*devicePixelRatio);
  canvas.height = Math.round(h*devicePixelRatio);
  ctx.scale(canvas.width/w, canvas.height/h);
  const legend = document.getElementById(id + "Legend");
  legend.replaceChildren();
  for (const trace of series) {
    trace.peak = trace.values.indexOf(Math.max(...trace.values));
    const entry = document.createElement("span");
    const key = document.createElement("i");
    key.style.setProperty("--series",trace.color);
    key.className = trace.style || "";
    const peak = document.createElement("strong");
    peak.textContent = signed(bias[trace.peak],real ? 0 : 1) + " mV";
    entry.append(key,trace.label,peak);
    legend.append(entry);
  }
  const limit = real ? 36 : 60;
  const ticks = pair ? [-5,0,5,10,15,20] : [-3,-2,-1,0,1,2,3].map(v => v*limit/3);
  const [left,right] = pair ? [-8,24] : [-limit,limit];
  const values = series.flatMap(t => t.values);
  const span = Math.max(...values) - Math.min(...values);
  const step = [0.1,.2,.5,1,2,4,5,10,15,20].find(s => span <= 5*s) || 25;
  const lo = pair ? 4 : Math.floor(Math.min(...values)/step)*step;
  const hi = pair ? 14 : Math.max(lo+step, Math.ceil(Math.max(...values)/step)*step);
  const x = v => 49 + (v-left)/(right-left)*(w-65);
  const y = v => 10 + (hi-v)/(hi-lo)*(h-50);
  const font = Math.max(12, Math.min(15, innerWidth*.009));
  ctx.font = font + "px " + getComputedStyle(canvas).fontFamily;
  ctx.strokeStyle = "#d8dfe5";
  ctx.fillStyle = slate;
  ctx.textAlign = "center";
  ctx.beginPath();
  for (const v of ticks) {
    ctx.moveTo(x(v),y(lo)); ctx.lineTo(x(v),y(lo)+4);
    ctx.fillText(fmt(v),x(v),h-22);
  }
  ctx.fillText("Bias (mV)",x((left+right)/2),h-3);
  ctx.save();
  ctx.translate(12,(y(lo)+y(hi))/2);
  ctx.rotate(-Math.PI/2);
  ctx.fillText(real ? "dI/dV (nS)" : "dI/dV (norm.)",0,0);
  ctx.restore();
  ctx.textAlign = "right";
  for (let n = 0; n <= 6; n++) {
    const v = lo + n*(pair ? 2 : step);
    if (v > hi + 1e-6) break;
    ctx.moveTo(x(left),y(v)); ctx.lineTo(x(right),y(v));
    ctx.fillText(fmt(v,step < 1 ? 1 : 0),41,y(v)+4);
  }
  ctx.stroke();
  ctx.strokeStyle = "#8191a0";
  ctx.beginPath();
  ctx.moveTo(x(left),y(hi)); ctx.lineTo(x(left),y(lo)); ctx.lineTo(x(right),y(lo));
  ctx.stroke();
  ctx.lineJoin = "round";
  for (const trace of [...series].reverse()) {
    const {color,style,values,peak} = trace;
    ctx.strokeStyle = color;
    ctx.lineWidth = color === red ? 2.5 : 2;
    ctx.setLineDash(style === "dash" ? [6,4] : []);
    ctx.beginPath();
    values.forEach((v,j) => {
      if (bias[j] < left || bias[j] > right) return;
      const px = x(bias[j]), py = y(v);
      if (style !== "dot") ctx.lineTo(px,py);
      else if (j % 2 === 0 || j === peak) {
        ctx.moveTo(px+2.35,py);
        ctx.arc(px,py,2.35,0,2*Math.PI);
      }
    });
    if (style === "dot") {
      ctx.fillStyle = "white";
      ctx.fill();
      ctx.lineWidth = 1.4;
    }
    ctx.stroke();
    if (style !== "dot") {
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(x(bias[peak]),y(values[peak]),4,0,2*Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = "white";
      ctx.lineWidth = 1.25;
      ctx.stroke();
    }
  }
}

export function drawCut(data,model,col) {
  spectrum("cut",data.bias,traces(data,model,col),Boolean(data.nu));
}

export function drawPair(data) {
  const fills = [-1.8,-1.7];
  const low = fills.map(v => columnAt(data.observed,data.nu.indexOf(v)));
  for (const [id,rows] of [["low",low],["high",data.high_cuts]]) {
    const series = rows.map((values,i) => ({
      label:"ν = " + fmt(fills[i],1), values, color:i ? red : ink, style:i ? "dash" : "",
    }));
    spectrum(id,data.bias,series,true,true);
  }
  const peak = row => signed(data.bias[row.indexOf(Math.max(...row))]) + " mV";
  document.getElementById("peakSummary").textContent =
    `The low-scan maximum changes from ${peak(low[0])} to ${peak(low[1])}. ` +
    `On the finer scan the maximum stays at ${peak(data.high_cuts[0])} for both fillings.`;
}

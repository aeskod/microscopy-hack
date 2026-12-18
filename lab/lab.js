import {request} from "./request.js";
import {createMap, drawCut, drawPair, fmt, signed} from "./plots.js";

const $ = id => document.getElementById(id);
const fields = [
  ["theta", "Twist angle θ", 2, "°"],
  ["eps", "Dielectric constant ε", 0, ""],
  ["w0w1", "Tunnelling ratio w₀/w₁", 1, ""],
];
const maps = [0,1,2].map(i => createMap(i, selectColumn, step => selectColumn(column+step)));
const methods = {baseline:"Baseline", probe:"Probe"};
const cache = new Map();
let data, current, coordinates, column, model, difference;
let method = "probe", real = false, requestId = 0;

function position() {
  return real ? -1.8 : $("sample").value === "pe_2659" ? 19 : 0;
}

function selectColumn(index) {
  column = Math.max(0,Math.min(index,coordinates.length-1));
  const value = coordinates[column];
  const text = real ? "ν = " + fmt(value,1) : signed(value) + " V";
  $("voltage").value = text;
  $("left").disabled = column === 0;
  $("right").disabled = column === coordinates.length-1;
  $("return").hidden = value === position();
  for (const map of maps) map.move(column,text);
  drawCut(data,model,column);
}

function ranked() {
  return [...data.candidates].sort((a,b) => a[method].rank-b[method].rank);
}

function sliders() {
  $("sliders").replaceChildren();
  for (const [key,label] of fields) {
    const options = [...new Set(data.candidates.map(c => c[key]))].sort((a,b) => a-b);
    const row = document.createElement("div");
    row.className = "control";
    row.innerHTML = `<label for="${key}">${label}</label>
      <input id="${key}" type="range" min="0" max="${options.length-1}"><output for="${key}"></output>`;
    $("sliders").append(row);
    const input = $(key);
    input.optionsList = options;
    input.oninput = () => {
      const choices = ranked().filter(c => c[key] === options[input.value]);
      const distance = c => fields.reduce((sum,[k]) => {
        const grid = $(k).optionsList;
        return sum + Math.abs(grid.indexOf(c[k])-grid.indexOf(current[k]));
      },0);
      // Stable sort keeps method rank as the tie-breaker on an incomplete grid.
      choose(choices.sort((a,b) => distance(a)-distance(b))[0]);
    };
  }
}

function updateSliders() {
  for (const [key,,digits,unit] of fields) {
    const input = $(key);
    input.value = input.optionsList.indexOf(current[key]);
    const value = fmt(current[key],digits)+unit;
    input.nextElementSibling.value = value;
    input.setAttribute("aria-valuetext",value);
  }
}

function describeTemplate() {
  const source = current.name === data.source;
  updateSliders();
  $("identity").textContent = source ? "Known source" : "Selected template";
  $("source").hidden = source;
  $("movement").textContent = `Baseline ${current.baseline.rank} → Probe ${current.probe.rank}`;
  $("reset").disabled = current[method].rank === 1;
  $("metric").textContent = method === "probe" ? "Cosine similarity" : "Pearson r";
  $("score").textContent = fmt(current[method].score,4);
  const fit = current.calibration;
  $("calibration").textContent =
    `Gate offset ${signed(fit.gate_offset,4)} V, scale ${fmt(fit.gate_scale,5)} and quadratic coefficient ${signed(fit.gate_quadratic,3)} V per ν². ` +
    `Bias offset ${signed(fit.bias_offset,2)} mV, tip slope ${signed(fit.tip_slope,2)} mV per ν. ` +
    `Broadening setting ${fit.energy_resolution} of {0, 1, 2}, c-orbital weight ${fmt(fit.c_weight,2)}.`;
  $(method).checked = true;
}

function describeFit() {
  $(current.rank === 1 ? "bestAngle" : "reported").checked = true;
  $("metric").textContent = "RMSE (nS)";
  $("score").textContent = fmt(current.rmse,3);
  const measured = data.observed.flat();
  const mean = measured.reduce((sum,v) => sum+v,0)/measured.length;
  const variance = measured.reduce((sum,v) => sum+(v-mean)**2,0)/measured.length;
  const outside = data.nu.findIndex(v => v > -2.5);
  const errors = data.candidates.map(c => {
    const residuals = data.observed.flatMap((row,y) =>
      row.slice(outside).map((v,x) => v-c.model[y][x+outside]));
    return Math.sqrt(residuals.reduce((sum,v) => sum+v*v,0)/residuals.length);
  });
  $("angles").replaceChildren();
  for (const c of data.candidates) {
    const row = $("angles").insertRow();
    row.classList.toggle("selected",c === current);
    row.insertCell().textContent = fmt(c.theta,2) + (c.rank === 1 ? "° · Best fit" : "° · Reported");
    row.insertCell().textContent = fmt(c.rmse,3) + " nS";
    row.insertCell().textContent = fmt(errors[c.rank-1],3) + " nS";
    row.insertCell().textContent = fmt(100*(1-c.rmse**2/variance),2) + "%";
  }
  const sums = difference.reduce((totals,row) => {
    row.forEach((v,j) => totals[Number(data.nu[j] > -2.5)] += v*v);
    return totals;
  },[0,0]);
  const share = fmt(100*sums[0]/(sums[0]+sums[1]));
  const winner = data.candidates[errors.indexOf(Math.min(...errors))];
  $("region").textContent = `The nine boxed columns account for ${share}% of the squared error. Outside the box, ${fmt(winner.theta,2)}° has the lower RMSE with both fits held fixed.`;
}

function approximate() {
  return !real && document.body.dataset.precision === "12bit";
}

function render() {
  $("save").textContent = approximate() ? "Export 12-bit CSV" : "Export CSV";
  const selected = real ? model : model[method];
  difference = data.observed.map((row,y) => row.map((v,x) => v-selected[y][x]));
  const rank = real ? current.rank : current[method].rank;
  $("rank").replaceChildren(String(rank),document.createElement("small"));
  $("rank").lastChild.textContent = " / " + (real ? 86 : data.candidates.length);
  if (real) describeFit();
  else describeTemplate();
  const title = real ? "IPT fit" : methods[method] + " template";
  maps[1].draw(`${title} · ${fmt(current.theta,2)}°`,selected);
  maps[2].draw(real ? "Measured − fitted" : "Input − template",difference);
  selectColumn(column);
}

async function choose(candidate) {
  const id = ++requestId;
  $("notice").hidden = true;
  $("save").disabled = true;
  try {
    let next = real ? candidate.model : cache.get(candidate.name);
    if (!next) {
      next = await request("/compare/"+$("sample").value+"/"+encodeURIComponent(candidate.name));
      if (id !== requestId) return;
      cache.set(candidate.name,next);
    }
    current = candidate;
    model = next;
    render();
  } catch (error) {
    if (id !== requestId) return;
    console.error(error);
    updateSliders();
    $("notice").textContent = "Template unavailable. The previous selection is still visible.";
    $("notice").hidden = false;
  } finally {
    if (id === requestId) $("save").disabled = false;
  }
}

async function load(experiment) {
  const id = ++requestId;
  real = experiment;
  document.body.classList.toggle("experiment",real);
  $(real ? "wong" : "dev").checked = true;
  $("workspace").hidden = true;
  $("status").hidden = false;
  $("retry").hidden = true;
  $("status").firstElementChild.textContent = real ? "Loading Wong A fits…" : "Loading 86 IPT template rankings…";
  $("save").disabled = true;
  try {
    const select = $("sample");
    if (!real && !select.length) {
      const samples = await request("/samples");
      if (id !== requestId) return;
      for (const name of samples) select.add(new Option(name,name));
      select.value = "pe_2659";
    }
    const result = await request(real ? "/wong" : "/compare/"+encodeURIComponent(select.value));
    if (id !== requestId) return;
    data = result;
    cache.clear();
    method = "probe";
    coordinates = real ? data.nu : data.gate;
    column = coordinates.indexOf(position());
    $("title").textContent = real ? "Wong device A" : "Microscope calibration";
    if (!real) {
      cache.set(data.candidates[0].name,data.models);
      sliders();
      $("prev").disabled = select.selectedIndex === 0;
      $("next").disabled = select.selectedIndex === select.length-1;
    }
    maps.forEach(map => map.setup(data));
    maps[0].draw(real ? "Measured dI/dV" : "Synthetic input",data.observed);
    $("workspace").hidden = false;
    $("status").hidden = true;
    await choose(data.candidates[0]);
  } catch (error) {
    if (id !== requestId) return;
    console.error(error);
    $("status").firstElementChild.textContent = real ?
      "Wong A unavailable. Could not load the saved fits." :
      "Could not load the dev map. Check the connection and try again.";
    $("retry").hidden = false;
  }
}

function showRanking() {
  $("order").textContent = `${$("sample").value} · Sorted by ${methods[method]} rank. Select an angle to inspect its template.`;
  const body = $("candidates");
  body.replaceChildren();
  for (const c of ranked()) {
    const row = body.insertRow();
    row.classList.toggle("selected",c === current);
    const button = document.createElement("button");
    button.textContent = fmt(c.theta,2)+"°";
    button.setAttribute("aria-label",`Select ${methods[method]} rank ${c[method].rank}`);
    button.onclick = () => { $("ranks").close(); choose(c); };
    row.insertCell().append(button);
    const label = [c.name === data.source && "Source",c === current && "Selected"].filter(Boolean).join(" · ");
    for (const value of [c.eps,c.w0w1,c.baseline.rank,c.probe.rank,label]) row.insertCell().textContent = value;
  }
  $("ranks").showModal();
  $("ranks").querySelector(".scroll").scrollTop = 0;
}

function saveCSV() {
  const header = ["sample","method","model","theta_deg","eps","w0w1","rank"];
  const prefix = [real ? "wong2020_fig1c_low" : $("sample").value,real ? "low_both" : method,
    current.name,current.theta,current.eps,current.w0w1,real ? current.rank : current[method].rank];
  const metric = real ? "rmse_nS" : method === "probe" ? "cosine" : "pearson_r";
  const unit = real ? "nS" : "norm";
  header.push(metric,real ? "nu" : "gate_V","bias_mV","observed_"+unit,"model_"+unit,"difference_"+unit);
  prefix.push(real ? current.rmse : current[method].score);
  const rows = [header.join(",")];
  const selected = real ? model : model[method];
  data.bias.forEach((bias,y) => coordinates.forEach((v,x) => {
    rows.push([...prefix,v,bias,data.observed[y][x],selected[y][x],difference[y][x]].join(","));
  }));
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([rows.join("\r\n")],{type:"text/csv"}));
  link.download = prefix.slice(0,3).join("_") + (approximate() ? "_12bit.csv" : ".csv");
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href),1000);
}

$("dev").onchange = () => load(false);
$("wong").onchange = () => load(true);
$("retry").onclick = () => load(real);
$("sample").onchange = () => load(false);
$("prev").onclick = () => { $("sample").selectedIndex--; load(false); };
$("next").onclick = () => { $("sample").selectedIndex++; load(false); };
$("left").onclick = () => selectColumn(column-1);
$("right").onclick = () => selectColumn(column+1);
$("return").onclick = () => selectColumn(coordinates.indexOf(position()));
$("restore").onclick = () => {
  if (!real) $("sample").value = "pe_2659";
  load(real);
};
for (const key in methods) $(key).onchange = () => { method = key; render(); };
$("bestAngle").onchange = () => choose(data.candidates[0]);
$("reported").onchange = () => choose(data.candidates[1]);
$("source").onclick = () => choose(data.candidates.find(c => c.name === data.source));
$("reset").onclick = () => choose(ranked()[0]);
$("save").onclick = saveCSV;
$("help").onclick = () => $("info").showModal();
$("ranking").onclick = showRanking;
$("exchange").onclick = () => { $("peaks").showModal(); drawPair(data); };
document.addEventListener("keydown",event => {
  if (event.key === "Escape" && !document.querySelector("dialog[open]")) maps.forEach(map => map.zoom(false));
});
new ResizeObserver(() => {
  if (model && !$("workspace").hidden) drawCut(data,model,column);
}).observe($("cutChart"));
new ResizeObserver(() => {
  if ($("peaks").open) drawPair(data);
}).observe($("lowChart"));
load(false);

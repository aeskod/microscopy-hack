"""Render an offline heatmap from the GPU validation point tables."""

import argparse
import csv
import json
import math
from pathlib import Path


METRICS = ("A_f", "A_c", "d_mu", "d_n_f")


def read_points(path):
    groups = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            map_name, target = row["name"], float(row["target"])
            group = groups.setdefault(row["mode"], {})
            targets = group.setdefault(map_name, {})
            values = [float(row[key]) if row.get(key) else None for key in METRICS]
            if not math.isfinite(target) or any(x is not None and not math.isfinite(x) for x in values):
                raise ValueError(f"Non-finite value at {map_name}, ν={target} in {path}")
            if target in targets:
                raise ValueError(f"Duplicate point at {map_name}, ν={target} in {path}")
            targets[target] = [row["ok"] == "True", row["problem"] == "True", *values]
    if not groups:
        raise ValueError(f"No point comparisons in {path}")
    return groups


HTML = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Проверка точности GPU · Cascade Hunters</title>
<style>
:root {
  color-scheme: light; --ink: #17243a; --muted: #4f5f74; --line: #d5deeb;
  --surface: #fff; --page: #f4f7fb; --focus: #0757b3;
  font: 15px/1.5 system-ui, sans-serif;
}
* { box-sizing: border-box; }
body { margin: 0; color: var(--ink); background: var(--page); }
main { max-width: 1480px; padding: 32px clamp(16px, 4vw, 56px) 40px; margin: auto; }
h1 { margin: 0 0 8px; font-size: clamp(1.7rem, 3vw, 2.5rem); line-height: 1.2; }
h2 { margin: 0; font-size: 1.1rem; }
p { margin: 0; }
.subtitle, .hint, .note, .stats { color: var(--muted); }
.panel { margin-top: 24px; background: var(--surface); border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
.controls { display: flex; flex-wrap: wrap; gap: 12px 20px; align-items: end; padding: 18px; }
.controls label { display: grid; gap: 4px; font-weight: 600; }
select, input { min-height: 42px; padding: 5px 10px; color: var(--ink); font: inherit; font-weight: 400;
  border: 1px solid #92a1b6; border-radius: 7px; background: var(--surface); max-width: 100%; }
.note, .legend, .stats, .hint { padding: 0 18px 12px; }
.legend { display: flex; align-items: center; flex-wrap: wrap; gap: 6px 14px; font-size: .875rem; }
.item { display: inline-flex; gap: 5px; align-items: center; }
.key { width: 16px; height: 16px; display: inline-block; border: 1px solid #68788d; border-radius: 3px; }
#detail { padding: 12px 18px; border-top: 1px solid var(--line); background: #f8faff; min-height: 78px; }
#detail strong { overflow-wrap: anywhere; }
.grid { max-height: 67vh; overflow: auto; border-top: 1px solid var(--line); }
table { border-collapse: separate; border-spacing: 1px; width: 100%; background: var(--line); }
th { text-align: center; font-weight: 550; background: #f2f6fc; }
thead th { position: sticky; top: 0; z-index: 2; min-width: 25px; }
tr > th:first-child { position: sticky; left: 0; text-align: left; padding: 1px 8px; z-index: 1; white-space: nowrap; }
thead tr > th:first-child { z-index: 3; padding-block: 6px; }
tbody th, thead th { font: 12px/1.4 ui-monospace, monospace; }
td { height: 21px; padding: 0; border: 1px solid transparent; }
td:focus, td:hover { outline: 2px solid var(--focus); outline-offset: -1px; z-index: 1; position: relative; }
:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
.bin-0 { background: #eef6fa; }
.bin-1 { background: #c8e5ef; }
.bin-2 { background: #8cc8de; }
.bin-3 { background: #4899be; }
.bin-4 { background: #1c6897; }
.bin-5 { background: #15385d; }
.mismatch { box-shadow: inset 0 0 0 2px #af411d; }
.failed { background: repeating-linear-gradient(135deg, #fadccf 0 3px, #b75331 3px 5px); }
.missing { background: #e3e8ef; }
.unavailable { background: repeating-linear-gradient(135deg, #e3e8ef 0 4px, #a6afbe 4px 5px); }
.empty { padding: 28px 18px; }
</style>
</head>
<body>
<main>
<h1>Проверка точности GPU</h1>
<p class="subtitle">Cascade Hunters 2.3 · Каждая строка соответствует карте параметров, каждый столбец — номинальному заполнению ν.</p>
<section class="panel" aria-label="Карта расхождений">
  <div class="controls">
    <label>Сравнение <select id="comparison"></select></label>
    <label>Величина <select id="metric">
      <option value="0">Относительная L2 для A_f</option>
      <option value="1">Относительная L2 для A_c</option>
      <option value="2">|Δμ|, мэВ</option>
      <option value="3">|Δn_f|</option>
    </select></label>
    <label>Название карты <input id="filter" type="search" placeholder="Например, th1.06"></label>
  </div>
  <p id="note" class="note"></p>
  <div id="legend" class="legend" aria-label="Обозначения"></div>
  <p id="stats" class="stats" aria-live="polite"></p>
  <p class="hint">Наведите курсор на ячейку или перемещайтесь между ячейками стрелками после входа по Tab.</p>
  <div id="detail"><h2>Данные ячейки</h2><p>Выберите точку на карте.</p></div>
  <div id="grid" class="grid" aria-label="Матрица расхождений"></div>
</section>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
const datasets = JSON.parse(document.getElementById('data').textContent);
const el = id => document.getElementById(id);
const comparison = el('comparison');
const metric = el('metric');
const grid = el('grid');
const names = {fp64: 'FP64', mixed: 'Mixed', accelerated: 'Accelerated', reverse: 'Reverse', parallel: 'Parallel'};
const label = mode => names[mode] || mode;
const fill = nu => Number(nu).toLocaleString('ru-RU', {maximumFractionDigits: 2});
const format = new Intl.NumberFormat('ru-RU', {maximumSignificantDigits: 4});
const options = [];
for (const [kind, modes] of Object.entries(datasets)) {
  const group = document.createElement('optgroup');
  group.label = kind === 'official' ? 'GPU и официальные карты' : 'Сравнение режимов GPU';
  for (const [mode, maps] of Object.entries(modes)) {
    const names = mode.split('__');
    const option = document.createElement('option');
    option.value = options.length;
    option.textContent = kind === 'official' ? label(mode) + ' к публикации'
      : label(names[1]) + ' к ' + label(names[0]);
    options.push({kind, names, maps});
    group.append(option);
  }
  comparison.append(group);
}

const limits = [
  [0.0001, 0.001, 0.01, 0.05, 0.2],
  [0.0001, 0.001, 0.01, 0.05, 0.2],
  [0.0001, 0.001, 0.01, 0.1, 1],
  [0.000001, 0.00001, 0.0001, 0.001, 0.01],
];
const noteByMode = {
  reverse: 'Reverse использует Mixed и проходит узлы от большего ν к меньшему.',
  parallel: 'Parallel запущен из состояний Mixed при той же температуре. Такой старт проверяет устойчивость результата Mixed.',
};
let activeCell;

function number(value, field, absolute = false) {
  const scaled = (absolute ? Math.abs(value) : value) * (field < 2 ? 100 : 1);
  const magnitude = Math.abs(scaled);
  const text = magnitude > 0 && magnitude < 0.0001
    ? scaled.toExponential(2).replace('.', ',') : format.format(scaled);
  return text + (field < 2 ? ' %' : field === 2 ? ' мэВ' : '');
}

function legend(field) {
  const entries = limits[field].map((value, index) => [
    'bin-' + index, index ? number(limits[field][index - 1], field) + ' – ' + number(value, field) : '≤ ' + number(value, field),
  ]);
  entries.push(['bin-5', '> ' + number(limits[field][4], field)],
    ['bin-1 mismatch', 'Спектральное расхождение > 5 %'], ['failed', 'Нет валидного решения'],
    ['missing', 'Узел отсутствует'], ['unavailable', 'Нет значения']);
  el('legend').replaceChildren(...entries.map(([color, text]) => {
    const tag = document.createElement('span');
    tag.className = 'item';
    const key = document.createElement('span');
    key.className = 'key ' + color;
    key.setAttribute('aria-hidden', 'true');
    tag.append(key, text);
    return tag;
  }));
}

function present(cell) {
  el('detail').querySelector('h2').textContent = cell.dataset.title;
  el('detail').querySelector('p').textContent = cell.dataset.description;
}

function render() {
  const {kind, names, maps} = options[comparison.value];
  const field = Number(metric.value);
  const filter = el('filter').value.trim().toLowerCase();
  const mapNames = Object.keys(maps).sort().filter(name => name.toLowerCase().includes(filter));
  const nus = [...new Set(Object.values(maps).flatMap(points => Object.keys(points)))].sort((a, b) => a - b);
  legend(field);
  el('note').textContent = [kind === 'gpu' ? 'L2 нормирована на спектр режима, указанного после «к». Для μ и n_f показана разность со знаком в деталях.'
    : 'L2 нормирована на официальный спектр. Для μ и n_f показана разность со знаком в деталях.',
    ...names.map(name => noteByMode[name]).filter(Boolean)].join(' ');
  el('detail').querySelector('h2').textContent = 'Данные ячейки';
  el('detail').querySelector('p').textContent = 'Выберите точку на карте.';
  activeCell = undefined;
  grid.replaceChildren();
  if (!mapNames.length) {
    const message = document.createElement('p');
    message.className = 'empty';
    message.textContent = 'Карты с таким названием отсутствуют.';
    grid.append(message);
    el('stats').textContent = 'Показано карт 0.';
    return;
  }
  const table = document.createElement('table');
  table.setAttribute('aria-label', 'Матрица расхождений по параметрам и заполнению');
  const header = table.createTHead().insertRow();
  for (const text of ['Карта / ν', ...nus.map(fill)]) {
    const th = document.createElement('th');
    th.scope = 'col';
    th.textContent = text;
    header.append(th);
  }
  const counts = {valid: 0, failed: 0, mismatch: 0};
  const body = table.createTBody();
  for (const mapName of mapNames) {
    const row = body.insertRow();
    const th = document.createElement('th');
    th.scope = 'row';
    th.textContent = mapName;
    row.append(th);
    for (const nu of nus) {
      const point = maps[mapName][nu];
      const cell = row.insertCell();
      cell.tabIndex = activeCell ? -1 : 0;
      if (!activeCell) activeCell = cell;
      const title = mapName + ' · ν = ' + fill(nu);
      let description;
      if (!point) {
        cell.className = 'missing';
        description = 'Узел отсутствует.';
      } else if (!point[0]) {
        cell.className = 'failed';
        counts.failed++;
        description = 'Нет валидного решения для сравнения.';
      } else {
        const value = point[2 + field];
        const magnitude = Math.abs(value);
        const bin = limits[field].findIndex(limit => magnitude <= limit);
        cell.className = value === null ? 'unavailable' : 'bin-' + (bin < 0 ? 5 : bin);
        if (point[1]) {
          cell.classList.add('mismatch');
          counts.mismatch++;
        }
        counts.valid++;
        const labels = ['A_f', 'A_c', 'Δμ', 'Δn_f'];
        description = labels.map((name, index) => name + ' ' +
          (point[2 + index] === null ? 'нет значения' : number(point[2 + index], index))).join(' · ');
        if (point[1]) description += ' · Спектральное расхождение > 5 %.';
      }
      cell.dataset.title = title;
      cell.dataset.description = description;
      cell.setAttribute('aria-label', title + '. ' + description);
    }
  }
  grid.append(table);
  el('stats').textContent = 'Карт ' + mapNames.length + ' · Валидных точек ' + counts.valid
    + ' · Без валидного решения ' + counts.failed + ' · Со спектральным расхождением > 5 % ' + counts.mismatch;
}

grid.addEventListener('focusin', event => {
  const cell = event.target.closest('td');
  if (!cell) return;
  if (activeCell) activeCell.tabIndex = -1;
  cell.tabIndex = 0;
  activeCell = cell;
  present(cell);
});
grid.addEventListener('pointerover', event => {
  const cell = event.target.closest('td');
  if (cell) present(cell);
});
grid.addEventListener('click', event => {
  const cell = event.target.closest('td');
  if (cell) cell.focus();
});
grid.addEventListener('keydown', event => {
  const moves = {ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0]};
  if (!Object.hasOwn(moves, event.key)) return;
  const cell = event.target.closest('td');
  if (!cell) return;
  const [dy, dx] = moves[event.key];
  const row = cell.parentElement;
  const nextRow = row.parentElement.rows[row.sectionRowIndex + dy];
  const next = nextRow?.cells[cell.cellIndex + dx];
  event.preventDefault();
  if (next?.tagName === 'TD') next.focus();
});
comparison.addEventListener('change', render);
metric.addEventListener('change', render);
el('filter').addEventListener('input', render);
render();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/gpu_validation"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = {
        "official": read_points(args.input / "official_points.csv"),
        "gpu": read_points(args.input / "gpu_pairs_points.csv"),
    }
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    destination = args.output or args.input / "heatmap.html"
    destination.write_text(HTML.replace("__DATA__", payload), encoding="utf-8")


if __name__ == "__main__":
    main()

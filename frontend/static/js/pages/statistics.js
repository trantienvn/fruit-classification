import { get } from "../api.js";
import { classLabel, escapeHtml, fruitLabel, number, ripenessLabel } from "../utils.js";

function renderDays(rows) {
  const container = document.querySelector("#stats-day-chart");
  if (!rows?.length || rows.every((row) => !row.count)) {
    container.innerHTML = '<p class="chart-empty">Chưa có lượt phân loại trong 7 ngày gần nhất.</p>';
    return;
  }
  const max = Math.max(1, ...rows.map((row) => row.count));
  container.innerHTML = rows.map((row) => {
    const height = row.count ? Math.max(7, row.count / max * 92) : 2;
    const label = new Intl.DateTimeFormat("vi-VN", { weekday: "short" }).format(new Date(`${row.date}T12:00:00`));
    return `<div class="day-column" title="${escapeHtml(row.date)}: ${number(row.count)} lượt"><strong>${number(row.count)}</strong><div class="day-bar-wrap"><span class="day-bar" style="height:${height}px"></span></div><span>${escapeHtml(label)}</span></div>`;
  }).join("");
}

export function renderStatistics(data) {
  document.querySelector("#stats-total").textContent = number(data.total_predictions);
  document.querySelector("#stats-classes").textContent = `${data.unique_classes} / 9`;
  document.querySelector("#stats-latest").textContent = data.latest_at
    ? new Intl.DateTimeFormat("vi-VN", { dateStyle: "short", timeStyle: "short", timeZone: "UTC" }).format(new Date(data.latest_at))
    : "Chưa có";
  renderClassDistribution(data.by_class, Number(data.total_predictions) || 0);
  renderDays(data.by_day);
  renderBars(data.by_fruit.map((row) => ({ ...row, label: fruitLabel(row.fruit) })), "label", document.querySelector("#stats-fruit-chart"));
  renderBars(data.by_ripeness.map((row) => ({ ...row, label: ripenessLabel(row.ripeness) })), "label", document.querySelector("#stats-ripeness-chart"));
}

export async function mount() {
  try {
    renderStatistics(await get("/api/statistics"));
  } catch (error) {
    document.querySelectorAll(".chart-panel").forEach((panel) => {
      const chart = panel.querySelector(".chart-list, .day-chart");
      if (chart) chart.innerHTML = `<p class="chart-empty">${escapeHtml(error.message)}</p>`;
    });
  }
}

function renderClassDistribution(rows, total) {
  const container = document.querySelector("#stats-class-chart");
  const ranked = (rows || [])
    .map((row) => ({ ...row, count: Number(row.count) || 0, label: classLabel(row.class_name) }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label, "vi"));
  const maximum = Math.max(1, ...ranked.map((row) => row.count));
  const leader = ranked[0];
  const leaderText = leader && leader.count
    ? `<div class="distribution-leader"><span>Được phân loại nhiều nhất</span><strong>${escapeHtml(leader.label)}</strong><b>${number(leader.count)} lượt · ${((leader.count / Math.max(1, total)) * 100).toFixed(1)}%</b></div>`
    : "";

  container.innerHTML = `${leaderText}<div class="class-distribution-list">${ranked.map((row, index) => {
    const share = total ? (row.count / total) * 100 : 0;
    const width = row.count ? Math.max(5, (row.count / maximum) * 100) : 0;
    return `<div class="class-distribution-row ${index === 0 && row.count ? "is-leader" : ""}" title="${escapeHtml(row.label)}: ${number(row.count)} lượt (${share.toFixed(1)}%)">
      <span class="class-rank">${index + 1}</span>
      <span class="class-distribution-label">${escapeHtml(row.label)}</span>
      <span class="class-distribution-track"><span style="width:${width}%"></span></span>
      <strong class="class-distribution-count">${number(row.count)}</strong>
      <span class="class-distribution-share">${share.toFixed(1)}%</span>
    </div>`;
  }).join("")}</div>`;
}

function renderBars(rows, labelKey, container) {
  const maximum = Math.max(1, ...rows.map((row) => Number(row.count) || 0));
  container.innerHTML = rows.map((row) => {
    const value = Number(row.count) || 0;
    const width = value ? Math.max(3, (value / maximum) * 100) : 0;
    return `<div class="chart-row"><span class="chart-label" title="${escapeHtml(row[labelKey])}">${escapeHtml(row[labelKey])}</span><span class="chart-track"><span class="chart-fill" style="width:${width}%"></span></span><span class="chart-value">${number(value)}</span></div>`;
  }).join("");
}

"""Animated interactive Chart.js visualizations for PubGraph 3D."""

from __future__ import annotations

import json
from typing import Any


def render_animated_donut_chart(
    labels: list[str],
    values: list[int],
    colors: list[str],
    total: int,
    height_px: int = 400,
) -> str:
    """Return an animated Chart.js doughnut chart with count-up center & hover pop-out."""
    payload = json.dumps({"labels": labels, "values": values, "colors": colors, "total": int(total)})
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: {height_px}px; overflow: hidden;
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: #f5f3fa;
  }}
  .wrap {{
    position: relative; width: 100%; height: 100%;
    display: flex; flex-direction: column; align-items: center; justify-content: space-between;
    padding: 8px 6px 4px;
  }}
  .chart-box {{
    position: relative; width: 100%; max-width: 310px; height: {height_px - 88}px;
    display: grid; place-items: center;
  }}
  .glow-ring {{
    position: absolute; width: 210px; height: 210px; border-radius: 50%;
    background: radial-gradient(circle, rgba(203,186,255,0.16) 0%, rgba(217,247,151,0.06) 48%, transparent 72%);
    animation: ring-breathe 4.4s ease-in-out infinite;
    pointer-events: none;
  }}
  @keyframes ring-breathe {{
    0%, 100% {{ transform: scale(0.96); opacity: 0.7; }}
    50% {{ transform: scale(1.06); opacity: 1; }}
  }}
  .center-stat {{
    position: absolute; text-align: center; pointer-events: none;
    transition: transform 200ms ease;
  }}
  .center-val {{
    font-size: 28px; font-weight: 700; letter-spacing: -0.04em;
    font-variant-numeric: tabular-nums; color: #ffffff;
  }}
  .center-lbl {{
    font-size: 12px; color: #b9b3c8; margin-top: 3px;
    max-width: 135px; line-height: 1.25;
  }}
  .legend {{
    display: flex; flex-wrap: wrap; justify-content: center; gap: 8px 14px;
    padding-top: 6px; font-size: 12px; color: #d8d2e6;
  }}
  .leg-item {{
    display: inline-flex; align-items: center; gap: 6px; cursor: pointer;
    padding: 3px 8px; border-radius: 999px;
    transition: background 180ms ease, transform 180ms ease;
  }}
  .leg-item:hover {{ background: rgba(203,186,255,0.12); transform: translateY(-1px); }}
  .leg-dot {{ width: 9px; height: 9px; border-radius: 3px; display: inline-block; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="chart-box">
    <div class="glow-ring"></div>
    <canvas id="donut"></canvas>
    <div class="center-stat" id="centerStat">
      <div class="center-val" id="centerVal">0</div>
      <div class="center-lbl" id="centerLbl">Typed Entities</div>
    </div>
  </div>
  <div class="legend" id="legend"></div>
</div>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<script>
(function() {{
  const D = {payload};
  const valEl = document.getElementById("centerVal");
  const lblEl = document.getElementById("centerLbl");
  const legEl = document.getElementById("legend");

  // Smooth count-up animation for center total
  const start = performance.now();
  const dur = 1200;
  function countUp(now) {{
    const p = Math.min(1, (now - start) / dur);
    const eased = 1 - Math.pow(1 - p, 3);
    valEl.textContent = Math.round(D.total * eased).toLocaleString();
    if (p < 1) requestAnimationFrame(countUp);
  }}
  requestAnimationFrame(countUp);

  D.labels.forEach((lbl, i) => {{
    const el = document.createElement("span");
    el.className = "leg-item";
    el.innerHTML = `<i class="leg-dot" style="background:${{D.colors[i]}}"></i>${{lbl}}`;
    el.addEventListener("mouseenter", () => showSlice(i));
    el.addEventListener("mouseleave", resetCenter);
    legEl.appendChild(el);
  }});

  function showSlice(idx) {{
    const pct = D.total > 0 ? ((D.values[idx] / D.total) * 100).toFixed(1) : "0.0";
    valEl.textContent = D.values[idx].toLocaleString();
    valEl.style.color = D.colors[idx];
    lblEl.textContent = `${{D.labels[idx]}} (${{pct}}%)`;
  }}
  function resetCenter() {{
    valEl.textContent = D.total.toLocaleString();
    valEl.style.color = "#ffffff";
    lblEl.textContent = "Typed Entities";
  }}

  if (typeof Chart === "undefined") return;
  const ctx = document.getElementById("donut").getContext("2d");
  new Chart(ctx, {{
    type: "doughnut",
    data: {{
      labels: D.labels,
      datasets: [{{
        data: D.values,
        backgroundColor: D.colors,
        borderColor: "#1b1924",
        borderWidth: 3,
        hoverOffset: 14,
        borderRadius: 5
      }}]
    }},
    options: {{
      responsive: true,
      maintainAspectRatio: false,
      cutout: "70%",
      animation: {{
        animateRotate: true,
        animateScale: true,
        duration: 1450,
        easing: "easeOutQuart"
      }},
      plugins: {{
        legend: {{ display: false }},
        tooltip: {{
          backgroundColor: "rgba(20,18,28,0.94)",
          borderColor: "rgba(203,186,255,0.4)",
          borderWidth: 1,
          padding: 10,
          cornerRadius: 10,
          callbacks: {{
            label: c => ` ${{c.label}}: ${{Number(c.raw).toLocaleString()}}`
          }}
        }}
      }},
      onHover: (evt, active) => {{
        if (active && active.length) showSlice(active[0].index);
        else resetCenter();
      }}
    }}
  }});
}})();
</script>
</body>
</html>"""


def render_animated_scores_chart(
    x_labels: list[str],
    series: list[dict[str, Any]],
    height_px: int = 400,
) -> str:
    """Return an animated Chart.js multi-spline chart with progressive draw & glowing area fill."""
    payload = json.dumps({"x_labels": x_labels, "series": series})
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: {height_px}px; overflow: hidden;
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: #f5f3fa;
  }}
  .wrap {{ width: 100%; height: 100%; padding: 6px 8px 2px; position: relative; }}
</style>
</head>
<body>
<div class="wrap"><canvas id="scores"></canvas></div>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<script>
(function() {{
  const D = {payload};
  if (typeof Chart === "undefined") return;
  const ctx = document.getElementById("scores").getContext("2d");

  const limeGrad = ctx.createLinearGradient(0, 10, 0, {height_px - 60});
  limeGrad.addColorStop(0, "rgba(217, 247, 151, 0.28)");
  limeGrad.addColorStop(0.65, "rgba(189, 166, 250, 0.08)");
  limeGrad.addColorStop(1, "rgba(23, 21, 30, 0.0)");

  const datasets = D.series.map((s, idx) => ({{
    label: s.name,
    data: s.values,
    borderColor: s.color,
    backgroundColor: idx === 0 ? limeGrad : "transparent",
    fill: idx === 0,
    tension: 0.42,
    borderWidth: idx === 0 ? 3.4 : 2.6,
    pointRadius: 5.5,
    pointHoverRadius: 9,
    pointBackgroundColor: s.color,
    pointBorderColor: "#17151E",
    pointBorderWidth: 2
  }}));

  new Chart(ctx, {{
    type: "line",
    data: {{ labels: D.x_labels, datasets }},
    options: {{
      responsive: true,
      maintainAspectRatio: false,
      interaction: {{ mode: "index", intersect: false }},
      animations: {{
        y: {{
          from: 0.5,
          duration: 1250,
          easing: "easeOutQuart",
          delay: (c) => c.dataIndex * 110 + c.datasetIndex * 160
        }}
      }},
      scales: {{
        x: {{
          grid: {{ color: "rgba(203,186,255,0.06)" }},
          ticks: {{ color: "#cfc9de", font: {{ size: 12, weight: 500 }} }}
        }},
        y: {{
          min: 0.5,
          max: 1.02,
          grid: {{ color: "rgba(203,186,255,0.09)" }},
          ticks: {{ color: "#a9a2bc", font: {{ size: 11 }} }}
        }}
      }},
      plugins: {{
        legend: {{
          position: "bottom",
          labels: {{
            color: "#e6e0f5",
            usePointStyle: true,
            pointStyle: "circle",
            padding: 18,
            font: {{ size: 12, weight: 500 }}
          }}
        }},
        tooltip: {{
          backgroundColor: "rgba(20,18,28,0.95)",
          borderColor: "rgba(203,186,255,0.4)",
          borderWidth: 1,
          padding: 12,
          cornerRadius: 12,
          titleColor: "#D9F797",
          bodyColor: "#f5f3fa",
          callbacks: {{
            label: c => ` ${{c.dataset.label}}: ${{Number(c.raw).toFixed(4)}}`
          }}
        }}
      }}
    }}
  }});
}})();
</script>
</body>
</html>"""


def render_animated_bar_chart(
    x_labels: list[str],
    series: list[dict[str, Any]],
    height_px: int = 440,
) -> str:
    """Return an animated Chart.js grouped bar chart with rounded bars and staggered rise."""
    payload = json.dumps({"x_labels": x_labels, "series": series})
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: {height_px}px; overflow: hidden;
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: #f5f3fa;
  }}
  .wrap {{ width: 100%; height: 100%; padding: 6px 8px 2px; position: relative; }}
</style>
</head>
<body>
<div class="wrap"><canvas id="bars"></canvas></div>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<script>
(function() {{
  const D = {payload};
  if (typeof Chart === "undefined") return;
  const ctx = document.getElementById("bars").getContext("2d");

  const datasets = D.series.map(s => ({{
    label: s.name,
    data: s.values,
    backgroundColor: s.color + "dd",
    hoverBackgroundColor: s.color,
    borderColor: s.color,
    borderWidth: 1,
    borderRadius: 7,
    borderSkipped: "bottom",
    barPercentage: 0.82,
    categoryPercentage: 0.76
  }}));

  new Chart(ctx, {{
    type: "bar",
    data: {{ labels: D.x_labels, datasets }},
    options: {{
      responsive: true,
      maintainAspectRatio: false,
      interaction: {{ mode: "index", intersect: false }},
      animation: {{
        duration: 1300,
        easing: "easeOutQuart",
        delay: (c) => c.dataIndex * 85 + c.datasetIndex * 70
      }},
      scales: {{
        x: {{
          grid: {{ display: false }},
          ticks: {{ color: "#d8d2e6", font: {{ size: 12, weight: 500 }} }}
        }},
        y: {{
          min: 0,
          max: 1.05,
          grid: {{ color: "rgba(203,186,255,0.08)" }},
          ticks: {{ color: "#a9a2bc", font: {{ size: 11 }} }}
        }}
      }},
      plugins: {{
        legend: {{
          position: "bottom",
          labels: {{
            color: "#e6e0f5",
            usePointStyle: true,
            pointStyle: "rectRounded",
            padding: 14,
            font: {{ size: 11 }}
          }}
        }},
        tooltip: {{
          backgroundColor: "rgba(20,18,28,0.95)",
          borderColor: "rgba(203,186,255,0.4)",
          borderWidth: 1,
          padding: 12,
          cornerRadius: 12,
          titleColor: "#D9F797",
          bodyColor: "#f5f3fa",
          callbacks: {{
            label: c => ` ${{c.dataset.label}}: ${{Number(c.raw).toFixed(4)}}`
          }}
        }}
      }}
    }}
  }});
}})();
</script>
</body>
</html>"""


def render_animated_radar_chart(
    axis_labels: list[str],
    series: list[dict[str, Any]],
    height_px: int = 440,
) -> str:
    """Return an animated Chart.js radar profile chart with smooth radial bloom."""
    payload = json.dumps({"axis_labels": axis_labels, "series": series})
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: {height_px}px; overflow: hidden;
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: #f5f3fa;
  }}
  .wrap {{ width: 100%; height: 100%; padding: 6px 10px 2px; position: relative; }}
</style>
</head>
<body>
<div class="wrap"><canvas id="radar"></canvas></div>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<script>
(function() {{
  const D = {payload};
  if (typeof Chart === "undefined") return;
  const ctx = document.getElementById("radar").getContext("2d");

  const datasets = D.series.map(s => ({{
    label: s.name,
    data: s.values,
    borderColor: s.color,
    backgroundColor: s.color + "28",
    borderWidth: 2.5,
    pointRadius: 4.5,
    pointHoverRadius: 7.5,
    pointBackgroundColor: s.color,
    pointBorderColor: "#17151E",
    pointBorderWidth: 1.5
  }}));

  new Chart(ctx, {{
    type: "radar",
    data: {{ labels: D.axis_labels, datasets }},
    options: {{
      responsive: true,
      maintainAspectRatio: false,
      animation: {{
        duration: 1450,
        easing: "easeOutQuart"
      }},
      scales: {{
        r: {{
          min: 0.45,
          max: 1.02,
          angleLines: {{ color: "rgba(203,186,255,0.14)" }},
          grid: {{ color: "rgba(203,186,255,0.12)", circular: true }},
          pointLabels: {{
            color: "#e8e4f1",
            font: {{ size: 12, weight: 600 }},
            padding: 10
          }},
          ticks: {{
            display: true,
            backdropColor: "transparent",
            color: "#8f88a3",
            stepSize: 0.15,
            font: {{ size: 9 }}
          }}
        }}
      }},
      plugins: {{
        legend: {{
          position: "bottom",
          labels: {{
            color: "#e6e0f5",
            usePointStyle: true,
            pointStyle: "circle",
            padding: 12,
            font: {{ size: 10.5 }}
          }}
        }},
        tooltip: {{
          backgroundColor: "rgba(20,18,28,0.95)",
          borderColor: "rgba(203,186,255,0.4)",
          borderWidth: 1,
          padding: 10,
          cornerRadius: 10,
          titleColor: "#D9F797",
          bodyColor: "#f5f3fa",
          callbacks: {{
            label: c => ` ${{c.dataset.label}}: ${{Number(c.raw).toFixed(4)}}`
          }}
        }}
      }}
    }}
  }});
}})();
</script>
</body>
</html>"""

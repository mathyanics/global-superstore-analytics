document.addEventListener("DOMContentLoaded", () => {
  const navButtons = Array.from(document.querySelectorAll("[data-task]"));
  const views = Array.from(document.querySelectorAll("[data-view]"));

  function activateTask(taskName) {
    navButtons.forEach((button) => {
      const active = button.dataset.task === taskName;
      button.classList.toggle("active", active);
      button.setAttribute("aria-current", active ? "page" : "false");
    });
    views.forEach((view) => {
      view.classList.toggle("is-hidden", view.dataset.view !== taskName);
    });
    const url = new URL(window.location.href);
    url.hash = taskName;
    window.history.replaceState({}, "", url);

    // If switching to forecast task, render or refresh chart once visible
    if (taskName === "forecast") {
      setTimeout(renderForecastChart, 15);
    }
  }

  navButtons.forEach((button) => {
    button.addEventListener("click", () => activateTask(button.dataset.task));
  });

  const taskFromHash = window.location.hash.slice(1);
  if (taskFromHash && document.querySelector(`[data-view="${taskFromHash}"]`)) {
    activateTask(taskFromHash);
  }

  function renderForecastChart() {
    const chart = document.querySelector("#forecast-line-chart");
    const dataNode = document.querySelector("#forecast-chart-data");
    if (!chart || !dataNode) return;

    let chartData;
    try {
      chartData = JSON.parse(dataNode.textContent || "{}");
    } catch {
      return;
    }

    const history = chartData.history || [];
    const forecast = chartData.forecast || [];
    if (!forecast.length) return;

    while (chart.firstChild) {
      chart.removeChild(chart.firstChild);
    }

    const namespace = "http://www.w3.org/2000/svg";
    const width = 600;
    const height = 240;
    const margin = { top: 22, right: 30, bottom: 36, left: 62 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;

    chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
    chart.setAttribute("preserveAspectRatio", "xMidYMid meet");

    function add(tag, attributes = {}, text = "") {
      const node = document.createElementNS(namespace, tag);
      Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
      if (text) node.textContent = text;
      chart.appendChild(node);
      return node;
    }

    const combined = [
      ...history.map((p) => ({ date: p.date, sales: p.sales, isForecast: false })),
      ...forecast.map((p) => ({ date: p.date, sales: p.sales, lower: p.lower, upper: p.upper, isForecast: true })),
    ];

    const maxVal = Math.max(...combined.map((p) => (p.upper ? p.upper : p.sales)), 1);
    const minVal = Math.min(...combined.map((p) => (p.lower ? p.lower : p.sales)), 0);
    const roundedMax = Math.ceil(maxVal / 100000) * 100000;
    const roundedMin = Math.max(0, Math.floor(minVal / 100000) * 100000);

    const x = (index) => margin.left + (combined.length === 1 ? plotWidth / 2 : (index * plotWidth) / (combined.length - 1));
    const y = (val) => margin.top + plotHeight - ((val - roundedMin) / (roundedMax - roundedMin || 1)) * plotHeight;

    function compactValue(value) {
      if (value >= 1000000) return `$${(value / 1000000).toFixed(1)}M`;
      if (value >= 1000) return `$${Math.round(value / 1000)}K`;
      return `$${Math.round(value)}`;
    }

    // Gridlines & Y-Axis
    const ticks = 4;
    for (let t = 0; t <= ticks; t += 1) {
      const val = roundedMin + ((roundedMax - roundedMin) * t) / ticks;
      const pos = y(val);
      add("line", { x1: margin.left, y1: pos, x2: width - margin.right, y2: pos, stroke: "#edf2ee", "stroke-width": 1 });
      add("text", { x: margin.left - 10, y: pos + 4, fill: "#7c8c83", font: "11px 'Space Grotesk', sans-serif", "text-anchor": "end" }, compactValue(val));
    }

    // Historical Line
    if (history.length) {
      const histPoints = combined.slice(0, history.length);
      const histPath = histPoints.map((p, i) => `${i === 0 ? "M" : "L"} ${x(i).toFixed(1)} ${y(p.sales).toFixed(1)}`).join(" ");
      add("path", { d: histPath, fill: "none", stroke: "#267455", "stroke-width": 2.5, "stroke-linecap": "round" });
    }

    // Forecast Ribbon (95% CI Area)
    const fcStartIdx = history.length > 0 ? history.length - 1 : 0;
    const fcPoints = history.length > 0
      ? [combined[fcStartIdx], ...combined.slice(history.length)]
      : combined;

    if (fcPoints.length) {
      const upperPath = fcPoints.map((p, i) => `${i === 0 ? "M" : "L"} ${x(fcStartIdx + i).toFixed(1)} ${y(p.upper || p.sales).toFixed(1)}`).join(" ");
      const lowerReversed = fcPoints.slice().reverse().map((p, i) => `L ${x(fcStartIdx + fcPoints.length - 1 - i).toFixed(1)} ${y(p.lower || p.sales).toFixed(1)}`).join(" ");
      add("path", { d: `${upperPath} ${lowerReversed} Z`, fill: "rgba(42, 115, 194, 0.14)" });

      // Forecast Trajectory Line
      const fcLinePath = fcPoints.map((p, i) => `${i === 0 ? "M" : "L"} ${x(fcStartIdx + i).toFixed(1)} ${y(p.sales).toFixed(1)}`).join(" ");
      add("path", { d: fcLinePath, fill: "none", stroke: "#2a73c2", "stroke-width": 2.5, "stroke-dasharray": "5 4", "stroke-linecap": "round" });

      // Forecast transition vertical separator
      if (history.length > 0) {
        const splitX = x(history.length - 1);
        add("line", { x1: splitX, y1: margin.top, x2: splitX, y2: margin.top + plotHeight, stroke: "#749ac5", "stroke-dasharray": "3 3", "stroke-width": 1.5 });
        add("text", { x: splitX + 6, y: margin.top + 12, fill: "#2a73c2", font: "700 11px 'Space Grotesk', sans-serif" }, "PROJECTION");
      }
    }

    // Points and Tooltips
    combined.forEach((p, i) => {
      const isFc = p.isForecast;
      const pt = add("circle", {
        cx: x(i).toFixed(1),
        cy: y(p.sales).toFixed(1),
        r: isFc ? 4 : 3.5,
        fill: "#fff",
        stroke: isFc ? "#2a73c2" : "#267455",
        "stroke-width": isFc ? 2.5 : 2,
        class: "chart-point",
      });

      const title = document.createElementNS(namespace, "title");
      if (isFc) {
        title.textContent = `${p.date} (Forecast): $${Math.round(p.sales).toLocaleString("en-US")} [95% CI: $${Math.round(p.lower).toLocaleString("en-US")} - $${Math.round(p.upper).toLocaleString("en-US")}]`;
      } else {
        title.textContent = `${p.date} (Actual): $${Math.round(p.sales).toLocaleString("en-US")}`;
      }
      pt.appendChild(title);

      // X-Axis Labels
      add("text", { x: x(i).toFixed(1), y: height - 10, fill: isFc ? "#2a73c2" : "#6f7f76", font: `${isFc ? "600" : "500"} 11px 'Space Grotesk', sans-serif`, "text-anchor": "middle" }, p.date);
    });
  }

  // Initial render with slight delay to ensure layout is ready
  setTimeout(renderForecastChart, 20);
  window.addEventListener("resize", renderForecastChart);
});

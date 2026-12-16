document.addEventListener("DOMContentLoaded", () => {
  const chart = document.querySelector("#sales-trend");
  const dataNode = document.querySelector("#monthly-data");
  const forecastNode = document.querySelector("#forecast-data");
  const lorenzNode = document.querySelector("#lorenz-data");
  const modePills = document.querySelectorAll(".mode-pill");

  if (!chart || !dataNode) return;

  const series = JSON.parse(dataNode.textContent || "[]");
  const forecastSeries = forecastNode ? JSON.parse(forecastNode.textContent || "[]") : [];
  const lorenzData = lorenzNode ? JSON.parse(lorenzNode.textContent || "[]") : [];

  let currentMode = "sales_profit";

  function compactValue(value) {
    const absVal = Math.abs(value);
    const sign = value < 0 ? "-" : "";
    if (absVal >= 1000000) return `${sign}$${(absVal / 1000000).toFixed(1)}M`;
    if (absVal >= 1000) return `${sign}$${Math.round(absVal / 1000)}K`;
    return `${sign}$${Math.round(absVal)}`;
  }

  function renderTrendChart(mode) {
    chart.innerHTML = "";
    if (!series.length) return;

    const namespace = "http://www.w3.org/2000/svg";
    const width = 920;
    const height = 280;
    const margin = { top: 24, right: 72, bottom: 42, left: 72 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;

    chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
    chart.setAttribute("preserveAspectRatio", "xMidYMid meet");

    function add(tag, attributes = {}, text = "") {
      const node = document.createElementNS(namespace, tag);
      Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
      if (text) node.textContent = text;
      chart.append(node);
      return node;
    }

    if (mode === "sales_profit") {
      const maxSales = Math.max(...series.map((p) => p.sales), 1);
      const maxProfit = Math.max(...series.map((p) => Math.abs(p.profit)), 1);
      const roundedSales = Math.ceil(maxSales / 100000) * 100000;
      const roundedProfit = Math.ceil(maxProfit / 100000) * 100000;

      const x = (index) => margin.left + (series.length === 1 ? plotWidth / 2 : index * plotWidth / (series.length - 1));
      const ySales = (val) => margin.top + plotHeight - (val / roundedSales) * plotHeight;
      const yProfit = (val) => margin.top + plotHeight - (val / roundedProfit) * plotHeight;

      for (let tick = 0; tick <= 4; tick += 1) {
        const salesVal = (roundedSales * tick) / 4;
        const profitVal = (roundedProfit * tick) / 4;
        const pos = ySales(salesVal);
        add("line", { x1: margin.left, y1: pos, x2: width - margin.right, y2: pos, class: "chart-gridline" });
        add("text", { x: margin.left - 12, y: pos + 4, class: "chart-axis-label", "text-anchor": "end" }, compactValue(salesVal));
        add("text", { x: width - margin.right + 12, y: pos + 4, class: "chart-axis-label", "text-anchor": "start" }, compactValue(profitVal));
      }

      const salesPath = series.map((p, i) => `${i === 0 ? "M" : "L"} ${x(i)} ${ySales(p.sales)}`).join(" ");
      const profitPath = series.map((p, i) => `${i === 0 ? "M" : "L"} ${x(i)} ${yProfit(p.profit)}`).join(" ");
      const areaPath = `${salesPath} L ${x(series.length - 1)} ${margin.top + plotHeight} L ${x(0)} ${margin.top + plotHeight} Z`;

      add("path", { d: areaPath, class: "chart-area" });
      add("path", { d: salesPath, class: "chart-line chart-line-sales" });
      add("path", { d: profitPath, class: "chart-line chart-line-profit" });

      series.forEach((p, i) => {
        if (series.length <= 18 || i % Math.ceil(series.length / 12) === 0 || i === series.length - 1) {
          const sMark = add("circle", { cx: x(i), cy: ySales(p.sales), r: 3.5, class: "chart-point chart-point-sales" });
          const sTitle = document.createElementNS(namespace, "title");
          sTitle.textContent = `${p.month}: sales $${Math.round(p.sales).toLocaleString("en-US")}`;
          sMark.append(sTitle);

          const pMark = add("circle", { cx: x(i), cy: yProfit(p.profit), r: 3, class: "chart-point chart-point-profit" });
          const pTitle = document.createElementNS(namespace, "title");
          pTitle.textContent = `${p.month}: profit $${Math.round(p.profit).toLocaleString("en-US")}`;
          pMark.append(pTitle);
        }
        const showLabel = series.length <= 12 || i === 0 || i === series.length - 1 || i % 6 === 0;
        if (showLabel) {
          add("text", { x: x(i), y: height - 12, class: "chart-axis-label chart-month-label", "text-anchor": "middle" }, p.month);
        }
      });
    } else if (mode === "cum_profit") {
      const maxCum = Math.max(...series.map((p) => p.cum_profit || 0), 1);
      const roundedCum = Math.ceil(maxCum / 200000) * 200000;

      const x = (index) => margin.left + (series.length === 1 ? plotWidth / 2 : index * plotWidth / (series.length - 1));
      const yCum = (val) => margin.top + plotHeight - (val / roundedCum) * plotHeight;

      for (let tick = 0; tick <= 4; tick += 1) {
        const val = (roundedCum * tick) / 4;
        const pos = yCum(val);
        add("line", { x1: margin.left, y1: pos, x2: width - margin.right, y2: pos, class: "chart-gridline" });
        add("text", { x: margin.left - 12, y: pos + 4, class: "chart-axis-label", "text-anchor": "end" }, compactValue(val));
      }

      const cumPath = series.map((p, i) => `${i === 0 ? "M" : "L"} ${x(i)} ${yCum(p.cum_profit)}`).join(" ");
      const areaPath = `${cumPath} L ${x(series.length - 1)} ${margin.top + plotHeight} L ${x(0)} ${margin.top + plotHeight} Z`;

      add("path", { d: areaPath, class: "chart-area", style: "fill: rgba(193, 154, 73, 0.15);" });
      add("path", { d: cumPath, class: "chart-line", style: "stroke: #c19a49; stroke-width: 3;" });

      series.forEach((p, i) => {
        if (series.length <= 18 || i % Math.ceil(series.length / 12) === 0 || i === series.length - 1) {
          const mark = add("circle", { cx: x(i), cy: yCum(p.cum_profit), r: 3.5, style: "fill: #fff; stroke: #c19a49; stroke-width: 2;" });
          const title = document.createElementNS(namespace, "title");
          title.textContent = `${p.month}: cum profit $${Math.round(p.cum_profit).toLocaleString("en-US")}`;
          mark.append(title);
        }
        const showLabel = series.length <= 12 || i === 0 || i === series.length - 1 || i % 6 === 0;
        if (showLabel) {
          add("text", { x: x(i), y: height - 12, class: "chart-axis-label chart-month-label", "text-anchor": "middle" }, p.month);
        }
      });
    } else if (mode === "forecast") {
      const combined = [
        ...series.map((p) => ({ month: p.month, sales: p.sales, isForecast: false })),
        ...forecastSeries.map((p) => ({ month: p.month, sales: p.sales, lower: p.lower, upper: p.upper, isForecast: true })),
      ];

      const maxSales = Math.max(...combined.map((p) => p.upper || p.sales), 1);
      const roundedSales = Math.ceil(maxSales / 100000) * 100000;

      const x = (index) => margin.left + (combined.length === 1 ? plotWidth / 2 : index * plotWidth / (combined.length - 1));
      const y = (val) => margin.top + plotHeight - (val / roundedSales) * plotHeight;

      for (let tick = 0; tick <= 4; tick += 1) {
        const val = (roundedSales * tick) / 4;
        const pos = y(val);
        add("line", { x1: margin.left, y1: pos, x2: width - margin.right, y2: pos, class: "chart-gridline" });
        add("text", { x: margin.left - 12, y: pos + 4, class: "chart-axis-label", "text-anchor": "end" }, compactValue(val));
      }

      // History line
      const histPoints = combined.slice(0, series.length);
      const histPath = histPoints.map((p, i) => `${i === 0 ? "M" : "L"} ${x(i)} ${y(p.sales)}`).join(" ");
      add("path", { d: histPath, class: "chart-line chart-line-sales" });

      // Forecast line & confidence bounds
      if (forecastSeries.length) {
        const fcStartIdx = series.length - 1;
        const fcPoints = [combined[fcStartIdx], ...combined.slice(series.length)];
        const fcPath = fcPoints.map((p, i) => `${i === 0 ? "M" : "L"} ${x(fcStartIdx + i)} ${y(p.sales)}`).join(" ");

        // Confidence area
        const upperPath = fcPoints.map((p, i) => `${i === 0 ? "M" : "L"} ${x(fcStartIdx + i)} ${y(p.upper || p.sales)}`).join(" ");
        const lowerReversed = fcPoints.slice().reverse().map((p, i) => `L ${x(fcStartIdx + (fcPoints.length - 1 - i))} ${y(p.lower || p.sales)}`).join(" ");
        add("path", { d: `${upperPath} ${lowerReversed} Z`, class: "chart-forecast-area" });
        add("path", { d: fcPath, class: "chart-line chart-line-forecast" });

        // Add label indicator for forecast start
        const splitX = x(fcStartIdx);
        add("line", { x1: splitX, y1: margin.top, x2: splitX, y2: margin.top + plotHeight, stroke: "#749ac5", "stroke-dasharray": "3 3", "stroke-width": 1.5 });
        add("text", { x: splitX + 6, y: margin.top + 14, fill: "#2a73c2", font: "600 10px 'Space Grotesk', sans-serif" }, "PROJECTION 2015");
      }

      combined.forEach((p, i) => {
        const isFc = p.isForecast;
        if (isFc || i % 6 === 0 || i === series.length - 1) {
          const pt = add("circle", {
            cx: x(i),
            cy: y(p.sales),
            r: isFc ? 4 : 3,
            class: isFc ? "chart-point chart-point-forecast" : "chart-point chart-point-sales",
          });
          const t = document.createElementNS(namespace, "title");
          t.textContent = `${p.month}: ${isFc ? "forecast" : "actual"} $${Math.round(p.sales).toLocaleString("en-US")}`;
          pt.append(t);
        }
        if (i % 6 === 0 || i === combined.length - 1 || i === series.length - 1) {
          add("text", { x: x(i), y: height - 12, class: "chart-axis-label chart-month-label", "text-anchor": "middle" }, p.month);
        }
      });
    }
  }

  // Handle Tab Switchers
  modePills.forEach((pill) => {
    pill.addEventListener("click", () => {
      modePills.forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      currentMode = pill.getAttribute("data-mode");
      renderTrendChart(currentMode);
    });
  });

  renderTrendChart("sales_profit");

  // RENDER LORENZ CURVE (PARETO 80/20)
  const lorenzChart = document.querySelector("#lorenz-chart");
  if (lorenzChart && lorenzData.length) {
    const namespace = "http://www.w3.org/2000/svg";
    const width = 480;
    const height = 260;
    const margin = { top: 22, right: 24, bottom: 38, left: 52 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;

    lorenzChart.setAttribute("viewBox", `0 0 ${width} ${height}`);
    lorenzChart.setAttribute("preserveAspectRatio", "xMidYMid meet");

    function addL(tag, attributes = {}, text = "") {
      const node = document.createElementNS(namespace, tag);
      Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
      if (text) node.textContent = text;
      lorenzChart.append(node);
      return node;
    }

    const sortedLorenz = [...lorenzData].sort((a, b) => a.x - b.x);
    const rawMinY = Math.min(0, ...sortedLorenz.map((pt) => pt.y));
    const rawMaxY = Math.max(100, ...sortedLorenz.map((pt) => pt.y));
    const yMin = Math.floor(rawMinY / 25) * 25;
    const yMax = Math.ceil(rawMaxY / 25) * 25;
    const ySpan = yMax - yMin || 100;

    const x = (pct) => margin.left + (pct / 100) * plotWidth;
    const y = (pct) => margin.top + plotHeight - ((pct - yMin) / ySpan) * plotHeight;

    // Gridlines & Y-Axis labels
    const yStep = ySpan > 150 ? 50 : 25;
    for (let tick = yMin; tick <= yMax; tick += yStep) {
      const yPos = y(tick);
      const isBaseline = tick === 100 || tick === 0;
      addL("line", {
        x1: margin.left,
        y1: yPos,
        x2: width - margin.right,
        y2: yPos,
        stroke: isBaseline ? "#d4dfd6" : "#eaf0ea",
        "stroke-width": isBaseline ? 1.2 : 1,
        ...(tick === 100 && yMax > 100 ? { "stroke-dasharray": "3 3" } : {}),
      });
      addL("text", {
        x: margin.left - 8,
        y: yPos + 4,
        fill: "#68786f",
        font: "600 12px 'Space Grotesk', sans-serif",
        "text-anchor": "end",
      }, `${tick}%`);
    }

    // X-Axis labels
    [0, 25, 50, 75, 100].forEach((tick) => {
      const xPos = x(tick);
      addL("text", {
        x: xPos,
        y: height - 10,
        fill: "#68786f",
        font: "600 12px 'Space Grotesk', sans-serif",
        "text-anchor": "middle",
      }, `${tick}%`);
    });

    // 45-degree Equality Line (0,0) to (100,100)
    addL("line", {
      x1: x(0), y1: y(0),
      x2: x(100), y2: y(100),
      stroke: "#9cb0a3", "stroke-width": 1.5, "stroke-dasharray": "4 3",
    });

    // Lorenz Curve Path
    const lorenzPath = sortedLorenz.map((pt, i) => `${i === 0 ? "M" : "L"} ${x(pt.x)} ${y(pt.y)}`).join(" ");
    const areaPath = `${lorenzPath} L ${x(100)} ${y(0)} L ${x(0)} ${y(0)} Z`;

    addL("path", { d: areaPath, fill: "rgba(43, 119, 92, 0.12)" });
    addL("path", { d: lorenzPath, fill: "none", stroke: "#1f6b49", "stroke-width": 2.5, "stroke-linecap": "round" });

    // Markers on Lorenz Curve
    sortedLorenz.forEach((pt) => {
      const isInflection = pt.x === 20;
      const circle = addL("circle", {
        cx: x(pt.x),
        cy: y(pt.y),
        r: isInflection ? 5.5 : 3,
        fill: isInflection ? "#d3ef72" : "#fff",
        stroke: isInflection ? "#153f36" : "#1f6b49",
        "stroke-width": isInflection ? 2.5 : 1.5,
      });
      const t = document.createElementNS(namespace, "title");
      t.textContent = `Top ${pt.x}% Customers: ${pt.y}% of Total Profit`;
      circle.append(t);

      if (isInflection) {
        addL("line", { x1: x(20), y1: y(0), x2: x(20), y2: y(pt.y), stroke: "#153f36", "stroke-dasharray": "2 2", "stroke-width": 1.2 });
        addL("line", { x1: margin.left, y1: y(pt.y), x2: x(20), y2: y(pt.y), stroke: "#153f36", "stroke-dasharray": "2 2", "stroke-width": 1.2 });
        addL("text", {
          x: x(20) + 10,
          y: y(pt.y) + 16,
          fill: "#153f36",
          font: "700 13px 'Space Grotesk', sans-serif",
        }, `${pt.y}% Profit @ 20% Cust`);
      }
    });
  }
});

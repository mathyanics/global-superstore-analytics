document.addEventListener("DOMContentLoaded", () => {
  const chart = document.querySelector("#sales-trend");
  const dataNode = document.querySelector("#monthly-data");
  if (!chart || !dataNode) return;

  const series = JSON.parse(dataNode.textContent);
  if (!series.length) return;

  const namespace = "http://www.w3.org/2000/svg";
  const width = 920;
  const height = 280;
  const margin = { top: 20, right: 72, bottom: 40, left: 68 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const maxSales = Math.max(...series.map((point) => point.sales), 1);
  const maxProfit = Math.max(...series.map((point) => Math.abs(point.profit)), 1);
  const roundedSales = Math.ceil(maxSales / 100000) * 100000;
  const roundedProfit = Math.ceil(maxProfit / 100000) * 100000;
  const x = (index) => margin.left + (series.length === 1 ? plotWidth / 2 : index * plotWidth / (series.length - 1));
  const ySales = (value) => margin.top + plotHeight - value / roundedSales * plotHeight;
  const yProfit = (value) => margin.top + plotHeight - value / roundedProfit * plotHeight;

  function add(tag, attributes = {}, text = "") {
    const node = document.createElementNS(namespace, tag);
    Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
    if (text) node.textContent = text;
    chart.append(node);
    return node;
  }

  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  chart.setAttribute("preserveAspectRatio", "xMidYMid meet");

  for (let tick = 0; tick <= 4; tick += 1) {
    const salesValue = roundedSales * tick / 4;
    const profitValue = roundedProfit * tick / 4;
    const position = ySales(salesValue);
    add("line", { x1: margin.left, y1: position, x2: width - margin.right, y2: position, class: "chart-gridline" });
    add("text", { x: margin.left - 12, y: position + 4, class: "chart-axis-label", "text-anchor": "end" }, compactValue(salesValue));
    add("text", { x: width - margin.right + 12, y: position + 4, class: "chart-axis-label", "text-anchor": "start" }, compactValue(profitValue));
  }

  const salesPath = series.map((point, index) => `${index === 0 ? "M" : "L"} ${x(index)} ${ySales(point.sales)}`).join(" ");
  const profitPath = series.map((point, index) => `${index === 0 ? "M" : "L"} ${x(index)} ${yProfit(point.profit)}`).join(" ");
  const areaPath = `${salesPath} L ${x(series.length - 1)} ${margin.top + plotHeight} L ${x(0)} ${margin.top + plotHeight} Z`;
  add("path", { d: areaPath, class: "chart-area" });
  add("path", { d: salesPath, class: "chart-line chart-line-sales" });
  add("path", { d: profitPath, class: "chart-line chart-line-profit" });

  series.forEach((point, index) => {
    if (series.length <= 18 || index % Math.ceil(series.length / 12) === 0 || index === series.length - 1) {
      const salesMarker = add("circle", { cx: x(index), cy: ySales(point.sales), r: 3.5, class: "chart-point chart-point-sales" });
      const salesTitle = document.createElementNS(namespace, "title");
      salesTitle.textContent = `${point.month}: sales $${Math.round(point.sales).toLocaleString("en-US")}`;
      salesMarker.append(salesTitle);
      const profitMarker = add("circle", { cx: x(index), cy: yProfit(point.profit), r: 3, class: "chart-point chart-point-profit" });
      const profitTitle = document.createElementNS(namespace, "title");
      profitTitle.textContent = `${point.month}: profit $${Math.round(point.profit).toLocaleString("en-US")}`;
      profitMarker.append(profitTitle);
    }
    const showLabel = series.length <= 12 || index === 0 || index === series.length - 1 || index % 6 === 0;
    if (showLabel) {
      add("text", { x: x(index), y: height - 12, class: "chart-axis-label chart-month-label", "text-anchor": "middle" }, point.month);
    }
  });

  function compactValue(value) {
    if (value >= 1000000) return `$${(value / 1000000).toFixed(1)}M`;
    if (value >= 1000) return `$${Math.round(value / 1000)}K`;
    return `$${Math.round(value)}`;
  }
});

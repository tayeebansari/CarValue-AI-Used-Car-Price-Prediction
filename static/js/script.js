document.documentElement.classList.add("js");
const $ = (id) => document.getElementById(id);

const root = document.documentElement;
const showTheme = () => $("theme").setAttribute("aria-checked", root.dataset.theme === "light");
showTheme();
$("theme").addEventListener("click", () => {
  root.dataset.theme = root.dataset.theme === "light" ? "dark" : "light";
  try { localStorage.setItem("theme", root.dataset.theme); } catch (e) { /* storage blocked */ }
  showTheme();
});

$("menu").addEventListener("click", () => {
  const open = $("links").classList.toggle("open");
  $("menu").setAttribute("aria-expanded", open);
});

// Refreshing a result or dashboard page starts over with a blank form.
const resettable = document.querySelector("[data-reset]");
if (resettable && performance.getEntriesByType("navigation")[0]?.type === "reload") {
  location.replace(resettable.dataset.reset);
}

const form = $("form");
if (form) {
  const brand = $("brand"), model = $("model");
  const options = [...model.options].slice(1);
  const filterModels = () => {
    const chosen = model.selectedOptions[0];
    model.length = 1;
    options.filter((o) => o.dataset.brand === brand.value).forEach((o) => model.add(o));
    model.value = "";
    if (chosen && chosen.dataset.brand === brand.value) chosen.selected = true;
  };
  const busy = (on) => { $("submit").disabled = on; $("loading").hidden = !on; };
  filterModels();
  brand.addEventListener("change", filterModels);
  model.addEventListener("change", () => {
    const spec = JSON.parse(model.selectedOptions[0].dataset.spec || "{}");
    Object.entries(spec).forEach(([name, value]) => { $(name).value = value; });
  });
  form.addEventListener("submit", () => busy(true));
  window.addEventListener("pageshow", () => busy(false));
  $("clear").addEventListener("click", () => {
    form.querySelectorAll("input:not([type=hidden]), select").forEach((el) => {
      el.value = "";
      el.removeAttribute("aria-invalid");
    });
    form.querySelectorAll(".error").forEach((el) => el.remove());
    filterModels();
  });
}

if (window.METRICS) {
  if (!window.Chart) {
    $("chart-error").hidden = false;
  } else {
    const { actual, predicted, importance } = window.METRICS;
    Chart.defaults.color = "#7c8aa5";
    Chart.defaults.borderColor = "rgba(124,138,165,.25)";
    const axis = (text) => ({ title: { display: true, text } });
    const max = Math.max(...actual, ...predicted);
    const year = { type: "linear", ticks: { precision: 0, callback: (v) => String(v) }, title: { display: true, text: "Year" } };
    const plot = (id, type, datasets, x) => new Chart($(id), {
      type, data: { datasets }, options: { scales: { x, y: axis("Price (₹)") } },
    });
    if (window.CAR) {
      const { years, km, listings, you } = window.CAR;
      plot("years", "line", [{ label: "Estimate", data: years, borderColor: "#06B6D4" }], year);
      plot("km", "line", [{ label: "Estimate", data: km, borderColor: "#3B82F6" }], { type: "linear", ...axis("Kilometres") });
      plot("listings", "scatter", [
        { label: "Your estimate", data: [you], backgroundColor: "#F59E0B", pointRadius: 9, pointStyle: "rectRot" },
        { label: "Listings", data: listings, backgroundColor: "#06B6D4" },
      ], { ...year, offset: true });
    }
    plot("scatter", "scatter", [
      { label: "Test cars", data: actual.map((x, i) => ({ x, y: predicted[i] })), backgroundColor: "#06B6D4" },
      { label: "Perfect prediction", type: "line", data: [{ x: 0, y: 0 }, { x: max, y: max }], borderColor: "#3B82F6", pointRadius: 0 },
    ], { type: "linear", ...axis("Actual (₹)") });

    const errors = predicted.map((p, i) => p - actual[i]);
    const low = Math.min(...errors), width = (Math.max(...errors) - low) / 8 || 1;
    const counts = Array(8).fill(0);
    errors.forEach((e) => counts[Math.min(7, Math.floor((e - low) / width))]++);
    const bar = (id, labels, data, extra) => new Chart($(id), {
      type: "bar",
      data: { labels, datasets: [{ data, backgroundColor: "#3B82F6" }] },
      options: { plugins: { legend: { display: false } }, ...extra },
    });
    bar("errors", counts.map((_, i) => `${(low + i * width).toFixed(0)} to ${(low + (i + 1) * width).toFixed(0)}`),
        counts, { scales: { x: axis("Error (₹)"), y: axis("Cars") } });
    const ranked = Object.entries(importance).sort((a, b) => b[1] - a[1]);
    bar("importance", ranked.map((r) => r[0].replace("_", " ")), ranked.map((r) => r[1]), { indexAxis: "y" });
  }
}

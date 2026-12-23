(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const errorBox = byId("error");
  const sample = { nitrogen: 90, phosphorus: 45, potassium: 40, temperature: 27, humidity: 82, ph: 6.2, rainfall: 220 };

  function escapeHtml(value) {
    return String(value).replace(/[&<>]/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[character]);
  }

  function showError(message) { errorBox.textContent = message; }
  function clearError() { errorBox.textContent = ""; }

  function fillSelect(id, values, placeholder) {
    const select = byId(id);
    if (!select) throw new Error(`Missing select element: ${id}`);
    select.innerHTML = `<option value="" disabled selected>${placeholder}</option>${values.map((value) => `<option value="${escapeHtml(value)}">${escapeHtml(value)}</option>`).join("")}`;
  }

  function displayResult(form, html) {
    // The result belongs to the same module section as its form, not to a global result area.
    const tool = form.closest(".tool");
    if (!tool) throw new Error("The submitted form is not inside a prediction module.");
    const box = tool.querySelector(".result");
    if (!box) throw new Error("This prediction module has no result container.");
    box.innerHTML = html;
    box.hidden = false;
  }

  async function fetchJson(url, options) {
    const response = await fetch(url, options);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || "The server could not complete this request.");
    return data;
  }

  async function submitPrediction(form, endpoint, render) {
    clearError();
    const button = form.querySelector(".submit");
    const label = button && button.querySelector("span");
    if (!button || !label) throw new Error("The prediction button is incomplete.");
    const originalLabel = label.textContent;
    button.disabled = true;
    label.textContent = "Analyzing…";
    try {
      const data = await fetchJson(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(Object.fromEntries(new FormData(form))),
      });
      render(data);
      void loadHistory();
    } catch (error) {
      showError(error.message || "Unable to complete the prediction.");
    } finally {
      button.disabled = false;
      label.textContent = originalLabel;
    }
  }

  function bindForm(id, endpoint, renderHtml) {
    const form = byId(id);
    if (!form) throw new Error(`Missing form: ${id}`);
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      // Keep the form reference, rather than using event.currentTarget after an await.
      const submittedForm = event.currentTarget;
      void submitPrediction(submittedForm, endpoint, (data) => displayResult(submittedForm, renderHtml(data)));
    });
  }

  async function loadHistory() {
    const list = byId("historyList");
    if (!list) return;
    try {
      const items = await fetchJson("/api/history");
      list.innerHTML = items.length
        ? items.map((item) => `<div class="history-row"><span>${escapeHtml(item.prediction_type)} · ${escapeHtml(item.crop_name || item.prediction_result.fertilizer || "")}</span><small>${new Date(item.created_at).toLocaleDateString()}</small></div>`).join("")
        : '<p class="muted">No predictions yet.</p>';
    } catch (error) {
      list.innerHTML = '<p class="muted">Recent predictions are unavailable right now.</p>';
    }
  }

  async function loadOptions() {
    const data = await fetchJson("/api/options");
    fillSelect("fertilizerCrops", data.fertilizer.crops, "Select crop");
    fillSelect("soilTypes", data.fertilizer.soil_types, "Select soil type");
    fillSelect("yieldCrops", data.yield.crops, "Select crop");
    fillSelect("yieldStates", data.yield.states, "Select state");
    fillSelect("yieldDistricts", data.yield.districts, "Select district");
    const [startYear, endYear] = data.yield.year_range;
    const years = startYear ? Array.from({ length: endYear - startYear + 1 }, (_, index) => startYear + index) : [];
    fillSelect("yieldYears", years, "Select report year");
  }

  function bindTabs() {
    document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
      const panel = byId(tab.dataset.panel);
      if (!panel) return;
      document.querySelectorAll(".tab, .tool").forEach((element) => element.classList.remove("active"));
      tab.classList.add("active");
      panel.classList.add("active");
      clearError();
    }));
  }

  function initialize() {
    bindTabs();
    const sampleButton = byId("sampleBtn");
    const cropForm = byId("cropForm");
    sampleButton.addEventListener("click", () => Object.entries(sample).forEach(([name, value]) => { cropForm.elements[name].value = value; }));

    bindForm("cropForm", "/predict-crop", (data) => `<p class="eyebrow">BEST MATCH</p><div class="crop-name">${escapeHtml(data.crop)}</div><div class="confidence"><div><span style="width:${data.confidence}%"></span></div><b>${data.confidence}% confidence</b></div><p class="alternatives">Also consider: ${data.alternatives.map((item) => `${escapeHtml(item.crop)} (${item.confidence}%)`).join(" · ")}</p>`);
    bindForm("fertilizerForm", "/predict-fertilizer", (data) => `<p class="eyebrow">RECOMMENDED CATEGORY</p><div class="crop-name">${escapeHtml(data.fertilizer)}</div><p>${escapeHtml(data.reason)}</p><ul>${data.nutrient_notes.map((note) => `<li>${escapeHtml(note)}</li>`).join("")}</ul><p class="notice">${escapeHtml(data.precautions)}</p>`);
    bindForm("yieldForm", "/predict-yield", (data) => `<p class="eyebrow">HISTORICAL YIELD ESTIMATE</p><div class="yield-metric">${data.yield_tonnes_per_hectare} <small>tonnes / hectare</small></div><p><b>Estimated production:</b> ${data.estimated_production_tonnes} tonnes for ${data.area_hectares} hectares.</p><p>${escapeHtml(data.crop)} · ${escapeHtml(data.region)} · ${data.year}</p><div class="bar"><span style="width:${Math.min(100, data.yield_tonnes_per_hectare * 10)}%"></span></div><p class="notice">${escapeHtml(data.notice)} Model: ${escapeHtml(data.model)}; validation RMSE: ${data.metrics.rmse}.</p>`);

    loadOptions().catch(() => showError("Models have not been trained yet. Run python train_models.py, then restart the app."));
    void loadHistory();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initialize, { once: true });
  else initialize();
})();

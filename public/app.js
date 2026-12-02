let roiChartInstance = null;
let shapChartInstance = null;
let globalShapChartInstance = null;
let currentCustomers = [];

const fmtMoney = (n) => {
  const sign = n < 0 ? "-" : "";
  return `${sign}$${Math.abs(Math.round(n)).toLocaleString()}`;
};

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.remove("hidden");
  });
});

async function loadOverview() {
  const res = await fetch("/api/overview");
  const data = await res.json();
  const s = data.dataset_summary;

  document.getElementById("headerStats").innerHTML = `
    <span>Dataset: <strong class="text-white">${s.total_rows.toLocaleString()}</strong> rows</span>
    <span>Churn Rate: <strong class="text-amber-400">${(s.churn_rate * 100).toFixed(1)}%</strong></span>
    <span>Model: <strong class="text-emerald-400">${s.winner_model}</strong></span>
  `;
  document.getElementById("strategyScopeLabel").textContent =
    `Strategy Comparison (${s.test_rows.toLocaleString()} Test Customers)`;

  // Benchmark table
  const tbody = document.getElementById("benchmarkBody");
  tbody.innerHTML = data.model_benchmarks
    .map((m) => {
      const isWinner = m.name === s.winner_model;
      return `
        <tr class="${isWinner ? "bg-blue-500/10" : ""}">
          <td class="py-2.5 pr-4 font-semibold text-white">
            ${m.name} ${isWinner ? '<span class="ml-1.5 text-[10px] px-2 py-0.5 rounded bg-blue-500/25 text-blue-300">Served via ONNX</span>' : ""}
          </td>
          <td class="py-2.5 px-3 font-mono">${m.cv_pr_auc_mean.toFixed(4)} ± ${m.cv_pr_auc_std.toFixed(3)}</td>
          <td class="py-2.5 px-3 font-mono font-semibold text-emerald-400">${m.pr_auc.toFixed(4)}</td>
          <td class="py-2.5 px-3 font-mono">${m.roc_auc.toFixed(4)}</td>
          <td class="py-2.5 px-3 font-mono">${m.f1.toFixed(4)}</td>
          <td class="py-2.5 px-3 font-mono">${m.precision.toFixed(4)}</td>
          <td class="py-2.5 px-3 font-mono">${m.recall.toFixed(4)}</td>
        </tr>
      `;
    })
    .join("");

  // Global SHAP chart
  const ctx = document.getElementById("globalShapChart");
  if (globalShapChartInstance) globalShapChartInstance.destroy();
  globalShapChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels: data.global_shap.map((g) => g.label),
      datasets: [
        {
          label: "Mean |SHAP| Impact",
          data: data.global_shap.map((g) => g.mean_abs_shap),
          backgroundColor: "#3b82f6",
          borderRadius: 4,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: "#1e293b" }, ticks: { color: "#94a3b8" } },
        y: { grid: { display: false }, ticks: { color: "#e2e8f0" } },
      },
    },
  });
}

async function simulateRoi() {
  const offerCost = Number(document.getElementById("offerCost").value);
  const customerLtv = Number(document.getElementById("customerLtv").value);
  const acceptanceRate = Number(document.getElementById("acceptanceRate").value) / 100;

  document.getElementById("offerCostVal").textContent = `$${offerCost}`;
  document.getElementById("customerLtvVal").textContent = `$${customerLtv}`;
  document.getElementById("acceptanceRateVal").textContent = `${Math.round(acceptanceRate * 100)}%`;

  const res = await fetch("/api/simulate-roi", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ offerCost, customerLtv, acceptanceRate }),
  });
  const data = await res.json();
  const opt = data.optimal;

  document.getElementById("kpiThreshold").textContent = opt.threshold.toFixed(2);
  document.getElementById("kpiNetProfit").textContent = fmtMoney(opt.net_profit);
  document.getElementById("kpiRoiPct").textContent = `Campaign ROI: ${opt.roi_pct}%`;
  document.getElementById("kpiTargeted").textContent = opt.targeted.toLocaleString();
  document.getElementById("kpiCost").textContent = `Spend: ${fmtMoney(opt.campaign_cost)}`;
  document.getElementById("kpiSaved").textContent = opt.saved_customers;
  document.getElementById("kpiPrecRec").textContent = `Prec ${(opt.precision * 100).toFixed(0)}% / Rec ${(opt.recall * 100).toFixed(0)}%`;

  document.getElementById("cmTp").textContent = opt.tp;
  document.getElementById("cmFp").textContent = opt.fp;
  document.getElementById("cmFn").textContent = opt.fn;
  document.getElementById("cmTn").textContent = opt.tn;

  const targetAllEl = document.getElementById("baseTargetAll");
  targetAllEl.textContent = `${fmtMoney(data.baselines.target_all.net_profit)} (${data.baselines.target_all.targeted} users)`;
  targetAllEl.className = `font-mono ${data.baselines.target_all.net_profit >= 0 ? "text-slate-300" : "text-rose-400"}`;

  document.getElementById("baseDefaultHalf").textContent = `${fmtMoney(data.default_half.net_profit)} (${data.default_half.targeted} users)`;
  document.getElementById("baseOptimal").textContent = `${fmtMoney(opt.net_profit)} (${opt.targeted} users)`;

  const ctx = document.getElementById("roiChart");
  if (roiChartInstance) roiChartInstance.destroy();
  roiChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels: data.curve.map((r) => r.threshold.toFixed(2)),
      datasets: [
        {
          label: "Net Profit Saved ($)",
          data: data.curve.map((r) => r.net_profit),
          borderColor: "#10b981",
          backgroundColor: "rgba(16, 185, 129, 0.12)",
          fill: true,
          tension: 0.25,
          pointRadius: data.curve.map((r) => (r.threshold === opt.threshold ? 6 : 0)),
          pointBackgroundColor: "#3b82f6",
          pointBorderColor: "#ffffff",
          pointBorderWidth: 2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctxItem) => `Net Profit: ${fmtMoney(ctxItem.parsed.y)}`,
          },
        },
      },
      scales: {
        x: {
          title: { display: true, text: "Churn Probability Cutoff", color: "#94a3b8" },
          grid: { color: "#1e293b" },
          ticks: { color: "#94a3b8", maxTicksLimit: 10 },
        },
        y: {
          grid: { color: "#1e293b" },
          ticks: {
            color: "#94a3b8",
            callback: (v) => fmtMoney(v),
          },
        },
      },
    },
  });
}

async function loadCustomers() {
  const tier = document.getElementById("custTierFilter").value;
  const search = document.getElementById("custSearch").value;
  const params = new URLSearchParams({ tier, search, limit: "80" });
  const res = await fetch(`/api/customers?${params}`);
  const data = await res.json();
  currentCustomers = data.customers;

  document.getElementById("custCountLabel").textContent = `Showing ${currentCustomers.length} of ${data.total_matching} matching test customers`;
  const listEl = document.getElementById("customerList");
  listEl.innerHTML = currentCustomers
    .map((c, idx) => {
      const badgeColor =
        c.risk_tier === "High"
          ? "bg-rose-500/20 text-rose-300"
          : c.risk_tier === "Medium"
          ? "bg-amber-500/20 text-amber-300"
          : "bg-emerald-500/20 text-emerald-300";
      return `
        <button data-idx="${idx}" class="cust-row w-full text-left p-3 rounded-lg bg-slate-900/80 hover:bg-slate-800 border border-slate-800 transition flex items-center justify-between">
          <div>
            <div class="text-sm font-semibold text-white">${c.customer_id}</div>
            <div class="text-[11px] text-slate-400">${c.features.Contract} · ${c.features.InternetService} · ${c.features.tenure}m tenure</div>
          </div>
          <div class="text-right">
            <div class="text-sm font-bold text-white">${(c.churn_probability * 100).toFixed(1)}%</div>
            <span class="inline-block px-2 py-0.5 rounded text-[10px] font-semibold ${badgeColor}">${c.risk_tier}</span>
          </div>
        </button>
      `;
    })
    .join("");

  document.querySelectorAll(".cust-row").forEach((el) => {
    el.addEventListener("click", () => selectCustomer(currentCustomers[Number(el.dataset.idx)]));
  });

  if (currentCustomers.length > 0) selectCustomer(currentCustomers[0]);
}

function selectCustomer(c) {
  document.getElementById("customerDetailEmpty").classList.add("hidden");
  document.getElementById("customerDetail").classList.remove("hidden");

  document.getElementById("detId").textContent = c.customer_id;
  const badge = document.getElementById("detTierBadge");
  badge.textContent = `${c.risk_tier} Risk`;
  badge.className = `px-2.5 py-0.5 rounded-full text-xs font-semibold ${
    c.risk_tier === "High"
      ? "bg-rose-500/20 text-rose-300"
      : c.risk_tier === "Medium"
      ? "bg-amber-500/20 text-amber-300"
      : "bg-emerald-500/20 text-emerald-300"
  }`;

  document.getElementById("detActualBadge").textContent =
    c.actual_churn === 1 ? "Actual: Churned" : "Actual: Retained";
  document.getElementById("detMeta").textContent = `${c.features.Contract} · ${c.features.InternetService} · ${c.features.PaymentMethod}`;
  document.getElementById("detProb").textContent = `${(c.churn_probability * 100).toFixed(1)}%`;
  document.getElementById("detAction").textContent = c.recommended_action;

  const featEntries = Object.entries(c.features)
    .map(
      ([k, v]) => `
      <div class="p-2 rounded bg-slate-900 border border-slate-800">
        <div class="text-slate-400 truncate">${k.replaceAll("_", " ")}</div>
        <div class="font-semibold text-white mt-0.5">${v ?? "Missing (imputed)"}</div>
      </div>
    `
    )
    .join("");
  document.getElementById("detFeatures").innerHTML = featEntries;

  const ctx = document.getElementById("shapChart");
  if (shapChartInstance) shapChartInstance.destroy();
  shapChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels: c.top_drivers.map((d) => `${d.label} (${d.value ?? "N/A"})`),
      datasets: [
        {
          label: "SHAP Log-Odds Contribution",
          data: c.top_drivers.map((d) => d.shap_value),
          backgroundColor: c.top_drivers.map((d) => (d.shap_value >= 0 ? "#f43f5e" : "#10b981")),
          borderRadius: 4,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: "#1e293b" }, ticks: { color: "#94a3b8" } },
        y: { grid: { display: false }, ticks: { color: "#e2e8f0" } },
      },
    },
  });
}

async function runLivePredict(e) {
  if (e) e.preventDefault();
  const form = document.getElementById("predictForm");
  const formData = new FormData(form);
  const payload = Object.fromEntries(formData.entries());

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();

  const probEl = document.getElementById("liveProb");
  probEl.textContent = `${(data.churn_probability * 100).toFixed(1)}%`;
  probEl.className = `text-4xl font-extrabold mt-1 ${
    data.risk_tier === "High"
      ? "text-rose-400"
      : data.risk_tier === "Medium"
      ? "text-amber-400"
      : "text-emerald-400"
  }`;

  const tierEl = document.getElementById("liveTier");
  tierEl.textContent = `${data.risk_tier} Churn Risk`;
  document.getElementById("liveAction").textContent = data.recommended_action;

  const sigEl = document.getElementById("liveSignals");
  sigEl.innerHTML =
    data.signals.length === 0
      ? '<div class="text-slate-400">Balanced profile — no extreme risk triggers detected.</div>'
      : data.signals
          .map((s) => {
            const color =
              s.impact === "High Risk"
                ? "border-rose-500/40 bg-rose-500/10 text-rose-300"
                : s.impact === "Medium Risk"
                ? "border-amber-500/40 bg-amber-500/10 text-amber-300"
                : "border-emerald-500/40 bg-emerald-500/10 text-emerald-300";
            return `
              <div class="p-2.5 rounded border ${color}">
                <div class="font-semibold">${s.factor} · ${s.impact}</div>
                <div class="text-slate-300 mt-0.5">${s.detail}</div>
              </div>
            `;
          })
          .join("");
}

function setFormPreset(values) {
  const form = document.getElementById("predictForm");
  Object.entries(values).forEach(([k, v]) => {
    if (form.elements[k]) form.elements[k].value = v;
  });
  runLivePredict();
}

// Event bindings
["offerCost", "customerLtv", "acceptanceRate"].forEach((id) => {
  document.getElementById(id).addEventListener("input", simulateRoi);
});
document.getElementById("custTierFilter").addEventListener("change", loadCustomers);
document.getElementById("custSearch").addEventListener("input", loadCustomers);
document.getElementById("predictForm").addEventListener("submit", runLivePredict);

document.getElementById("presetRisk").addEventListener("click", () =>
  setFormPreset({
    tenure: 2,
    MonthlyCharges: 94.5,
    TotalCharges: 189.0,
    SeniorCitizen: "1",
    gender: "Female",
    Partner: "No",
    Dependents: "No",
    PhoneService: "Yes",
    MultipleLines: "Yes",
    InternetService: "Fiber optic",
    OnlineSecurity: "No",
    OnlineBackup: "No",
    DeviceProtection: "No",
    TechSupport: "No",
    StreamingTV: "Yes",
    StreamingMovies: "Yes",
    Contract: "Month-to-month",
    PaperlessBilling: "Yes",
    PaymentMethod: "Electronic check",
  })
);

document.getElementById("presetLoyal").addEventListener("click", () =>
  setFormPreset({
    tenure: 64,
    MonthlyCharges: 58.2,
    TotalCharges: 3724.8,
    SeniorCitizen: "0",
    gender: "Male",
    Partner: "Yes",
    Dependents: "Yes",
    PhoneService: "Yes",
    MultipleLines: "No",
    InternetService: "DSL",
    OnlineSecurity: "Yes",
    OnlineBackup: "Yes",
    DeviceProtection: "Yes",
    TechSupport: "Yes",
    StreamingTV: "No",
    StreamingMovies: "No",
    Contract: "Two year",
    PaperlessBilling: "No",
    PaymentMethod: "Bank transfer (automatic)",
  })
);

// Initial boot
(async function init() {
  await loadOverview();
  await simulateRoi();
  await loadCustomers();
  await runLivePredict();
})();

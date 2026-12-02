const express = require("express");
const cors = require("cors");
const fs = require("fs");
const path = require("path");
const ort = require("onnxruntime-node");

const app = express();
const PORT = process.env.PORT || 3000;

app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, "public")));

const ARTIFACTS_DIR = path.join(__dirname, "artifacts");
const DATA_PATH = path.join(ARTIFACTS_DIR, "dashboard_data.json");
const ONNX_PATH = path.join(ARTIFACTS_DIR, "churn_model.onnx");

let dashboardData = null;
let onnxSession = null;

const NUMERIC_FEATURES = [
  "tenure",
  "MonthlyCharges",
  "TotalCharges",
  "SeniorCitizen",
];

const CATEGORICAL_FEATURES = [
  "gender",
  "Partner",
  "Dependents",
  "PhoneService",
  "MultipleLines",
  "InternetService",
  "OnlineSecurity",
  "OnlineBackup",
  "DeviceProtection",
  "TechSupport",
  "StreamingTV",
  "StreamingMovies",
  "Contract",
  "PaperlessBilling",
  "PaymentMethod",
];

async function initEngine() {
  if (!fs.existsSync(DATA_PATH) || !fs.existsSync(ONNX_PATH)) {
    throw new Error(
      "Missing ML artifacts in artifacts/. Run `npm run train` first."
    );
  }
  dashboardData = JSON.parse(fs.readFileSync(DATA_PATH, "utf-8"));
  onnxSession = await ort.InferenceSession.create(ONNX_PATH);
  console.log(
    `Loaded ${dashboardData.customers.length} test customers & ONNX model (${ONNX_PATH})`
  );
}

function computeRoiForRow(row, offerCost, customerLtv, acceptanceRate) {
  const targeted = row.tp + row.fp;
  const campaignCost = targeted * offerCost;
  const savedCustomers = row.tp * acceptanceRate;
  const grossSaved = savedCustomers * customerLtv;
  const netProfit = grossSaved - campaignCost;
  const precision = targeted > 0 ? row.tp / targeted : 0;
  const recall = row.tp + row.fn > 0 ? row.tp / (row.tp + row.fn) : 0;
  const roiPct = campaignCost > 0 ? (netProfit / campaignCost) * 100 : 0;

  return {
    threshold: row.threshold,
    tp: row.tp,
    fp: row.fp,
    fn: row.fn,
    tn: row.tn,
    targeted,
    campaign_cost: Math.round(campaignCost),
    saved_customers: Number(savedCustomers.toFixed(1)),
    gross_saved: Math.round(grossSaved),
    net_profit: Math.round(netProfit),
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
    roi_pct: Number(roiPct.toFixed(1)),
  };
}

function deriveLiveDriversAndAction(input) {
  const signals = [];
  if (input.Contract === "Month-to-month") {
    signals.push({
      factor: "Month-to-Month Contract",
      impact: "High Risk",
      detail: "No term lock-in makes switching providers frictionless",
    });
  }
  if (input.tenure <= 12) {
    signals.push({
      factor: "Early-Tenure Customer",
      impact: "High Risk",
      detail: `${input.tenure} months tenure — highest churn window`,
    });
  }
  if (input.InternetService === "Fiber optic") {
    signals.push({
      factor: "Fiber Optic Service",
      impact: "Medium Risk",
      detail: "Fiber subscribers show higher price/service sensitivity",
    });
  }
  if (input.PaymentMethod === "Electronic check") {
    signals.push({
      factor: "Electronic Check Billing",
      impact: "Medium Risk",
      detail: "Manual payment method correlates with higher drop-off",
    });
  }
  if (input.TechSupport === "No" || input.OnlineSecurity === "No") {
    signals.push({
      factor: "Missing Protection Add-Ons",
      impact: "Medium Risk",
      detail: "No Tech Support / Online Security stickiness",
    });
  }
  if (input.MonthlyCharges >= 75) {
    signals.push({
      factor: "High Monthly Bill",
      impact: "Medium Risk",
      detail: `$${input.MonthlyCharges.toFixed(2)}/mo increases price-shopping risk`,
    });
  }
  if (input.Contract === "Two year" || input.Contract === "One year") {
    signals.push({
      factor: `${input.Contract} Contract`,
      impact: "Protective",
      detail: "Long-term contract commitment strongly lowers churn",
    });
  }
  if (input.tenure >= 36) {
    signals.push({
      factor: "Loyal Long Tenure",
      impact: "Protective",
      detail: `${input.tenure} months on network lowers churn risk`,
    });
  }

  let action = "Standard Loyalty Check-In";
  if (input.Contract === "Month-to-month") {
    action = "Offer 1-Year Contract Migration + 15% Loyalty Discount";
  } else if (input.InternetService === "Fiber optic") {
    action = "Proactive Fiber Quality Check + Speed/Price Bundle Audit";
  } else if (input.TechSupport === "No" || input.OnlineSecurity === "No") {
    action = "Bundle Free 3-Month Tech Support & Online Security Add-On";
  } else if (input.PaymentMethod === "Electronic check") {
    action = "Incentivize Auto-Pay (Card/Bank Transfer) with $10 Bill Credit";
  } else if (input.tenure <= 12) {
    action = "New-Customer Onboarding Concierge Call + Milestone Perk";
  }

  return { signals: signals.slice(0, 4), recommended_action: action };
}

app.get("/api/overview", (_req, res) => {
  res.json({
    dataset_summary: dashboardData.dataset_summary,
    model_benchmarks: dashboardData.model_benchmarks,
    global_shap: dashboardData.global_shap,
  });
});

app.post("/api/simulate-roi", (req, res) => {
  const offerCost = Math.max(1, Number(req.body.offerCost ?? 15));
  const customerLtv = Math.max(10, Number(req.body.customerLtv ?? 200));
  const acceptanceRate = Math.min(
    1,
    Math.max(0.05, Number(req.body.acceptanceRate ?? 0.4))
  );

  const curve = dashboardData.threshold_table.map((row) =>
    computeRoiForRow(row, offerCost, customerLtv, acceptanceRate)
  );

  const optimal = curve.reduce((best, cur) =>
    cur.net_profit > best.net_profit ? cur : best
  );

  const defaultHalf =
    curve.find((r) => Math.abs(r.threshold - 0.5) < 0.005) || optimal;

  // Target-everyone baseline (threshold = 0.0)
  const sampleRow = dashboardData.threshold_table[0];
  const totalCustomers =
    sampleRow.tp + sampleRow.fp + sampleRow.fn + sampleRow.tn;
  const totalChurners = sampleRow.tp + sampleRow.fn;
  const targetAllCost = totalCustomers * offerCost;
  const targetAllGross = totalChurners * acceptanceRate * customerLtv;
  const targetAllNet = Math.round(targetAllGross - targetAllCost);

  res.json({
    inputs: { offerCost, customerLtv, acceptanceRate },
    optimal,
    default_half: defaultHalf,
    baselines: {
      do_nothing: {
        targeted: 0,
        campaign_cost: 0,
        net_profit: 0,
        lost_ltv: Math.round(totalChurners * customerLtv),
      },
      target_all: {
        targeted: totalCustomers,
        campaign_cost: Math.round(targetAllCost),
        saved_customers: Number((totalChurners * acceptanceRate).toFixed(1)),
        net_profit: targetAllNet,
      },
    },
    curve,
  });
});

app.get("/api/customers", (req, res) => {
  const tier = String(req.query.tier || "All");
  const search = String(req.query.search || "").trim().toLowerCase();
  const limit = Math.min(200, Math.max(10, Number(req.query.limit || 50)));

  let list = dashboardData.customers;
  if (tier !== "All") {
    list = list.filter((c) => c.risk_tier === tier);
  }
  if (search) {
    list = list.filter(
      (c) =>
        c.customer_id.toLowerCase().includes(search) ||
        c.features.Contract.toLowerCase().includes(search) ||
        c.features.InternetService.toLowerCase().includes(search) ||
        c.features.PaymentMethod.toLowerCase().includes(search)
    );
  }

  res.json({
    total_matching: list.length,
    customers: list.slice(0, limit),
  });
});

app.post("/api/predict", async (req, res) => {
  try {
    const payload = req.body || {};
    const tenure = Number(payload.tenure ?? 12);
    const monthlyCharges = Number(payload.MonthlyCharges ?? 70);
    const totalChargesRaw = payload.TotalCharges;
    const totalCharges =
      totalChargesRaw === undefined ||
      totalChargesRaw === null ||
      String(totalChargesRaw).trim() === ""
        ? tenure * monthlyCharges
        : Number(totalChargesRaw);

    const parsed = {
      tenure,
      MonthlyCharges: monthlyCharges,
      TotalCharges: totalCharges,
      SeniorCitizen: Number(payload.SeniorCitizen ?? 0),
      gender: String(payload.gender ?? "Female"),
      Partner: String(payload.Partner ?? "No"),
      Dependents: String(payload.Dependents ?? "No"),
      PhoneService: String(payload.PhoneService ?? "Yes"),
      MultipleLines: String(payload.MultipleLines ?? "No"),
      InternetService: String(payload.InternetService ?? "Fiber optic"),
      OnlineSecurity: String(payload.OnlineSecurity ?? "No"),
      OnlineBackup: String(payload.OnlineBackup ?? "No"),
      DeviceProtection: String(payload.DeviceProtection ?? "No"),
      TechSupport: String(payload.TechSupport ?? "No"),
      StreamingTV: String(payload.StreamingTV ?? "No"),
      StreamingMovies: String(payload.StreamingMovies ?? "No"),
      Contract: String(payload.Contract ?? "Month-to-month"),
      PaperlessBilling: String(payload.PaperlessBilling ?? "Yes"),
      PaymentMethod: String(payload.PaymentMethod ?? "Electronic check"),
    };

    const feeds = {};
    for (const col of NUMERIC_FEATURES) {
      feeds[col] = new ort.Tensor(
        "float32",
        Float32Array.from([parsed[col]]),
        [1, 1]
      );
    }
    for (const col of CATEGORICAL_FEATURES) {
      feeds[col] = new ort.Tensor("string", [parsed[col]], [1, 1]);
    }

    const outputs = await onnxSession.run(feeds);
    // Output index 1 holds [P(stay), P(churn)] because zipmap=False
    const probOutputName = onnxSession.outputNames[1];
    const probs = outputs[probOutputName].data;
    const churnProb = Number(probs[1]);

    const riskTier =
      churnProb >= 0.65 ? "High" : churnProb >= 0.35 ? "Medium" : "Low";
    const { signals, recommended_action } = deriveLiveDriversAndAction(parsed);

    res.json({
      churn_probability: Number(churnProb.toFixed(4)),
      risk_tier: riskTier,
      signals,
      recommended_action,
    });
  } catch (err) {
    console.error("ONNX inference failed:", err);
    res.status(500).json({ error: "Inference failed", details: err.message });
  }
});

initEngine()
  .then(() => {
    app.listen(PORT, () => {
      console.log(`Churn ROI Engine running at http://localhost:${PORT}`);
    });
  })
  .catch((err) => {
    console.error(err.message);
    process.exit(1);
  });

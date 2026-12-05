const $ = (s) => document.querySelector(s);
const LABELS = {Credit_History:"Credit history",ApplicantIncome:"Your income",CoapplicantIncome:"Co-applicant income",
  LoanAmount:"Loan amount",Loan_Amount_Term:"Loan term",TotalIncome:"Household income",TotalIncomeLog:"Household income (log)",
  LoanAmountLog:"Loan amount (log)",LoanAmountPerIncome:"Loan to income",IncomePerDependent:"Income per dependent",
  EMI_to_Income_ratio:"Instalment to income",IsHighIncome:"High income",HasCoapplicant:"Has co-applicant",
  IsSelfEmployedHighLoan:"Self-employed, large loan"};
const label = (f) => LABELS[f] || f.replaceAll("_", " ");
const pct = (x) => Math.round(x * 100) + "%";

// Build elements with textContent so nothing from the server is read as HTML.
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}
async function api(path, body) {
  const res = await fetch(path, body && {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
  if (!res.ok) throw new Error(res.status === 429 ? "Too many questions. Wait a minute and try again." : "The service could not answer. Try again.");
  return res.json();
}

const form = $("#form");
function applicant() {
  const data = Object.fromEntries(new FormData(form));
  form.querySelectorAll("[type=range],[data-number]").forEach((i) => data[i.name] = Number(i.value));
  return data;
}
function readouts() {
  form.querySelectorAll("output").forEach((o) => {
    const v = Number(form.elements[o.dataset.for].value) * (o.dataset.unit === "thousands" ? 1000 : 1);
    o.textContent = "₹" + v.toLocaleString("en-IN");
  });
}
function scenarios(a) {
  const list = [["Borrow 25% less", {LoanAmount: Math.max(1, Math.round(a.LoanAmount * .75))}],
                ["Add ₹3,000 of co-applicant income", {CoapplicantIncome: a.CoapplicantIncome + 3000}]];
  if (a.Loan_Amount_Term < 480) list.push(["Repay over 480 months", {Loan_Amount_Term: 480}]);
  if (a.Credit_History !== 1) list.push(["Have a clean credit history", {Credit_History: 1}]);
  return list.map(([name, change]) => [name, {...a, ...change}]);
}

let latest = 0, lastDecision = "", timer;
async function review() {
  const run = ++latest, a = applicant(), options = scenarios(a);
  try {
    const [r, others] = await Promise.all([api("/predict", a), api("/predict/batch", options.map((o) => o[1]))]);
    if (run !== latest) return;  // a newer change is already on its way
    const ok = r.decision === "Approved", stamp = $("#stamp");
    $("#status").textContent = ""; $("#result").hidden = false;
    $("#score").textContent = pct(r.approval_probability);
    $("#needed").textContent = pct(r.threshold_used);
    stamp.textContent = ok ? "Approved" : "Declined";
    stamp.className = "stamp " + (ok ? "yes" : "no");
    if (r.decision !== lastDecision) { void stamp.offsetWidth; stamp.classList.add("go"); lastDecision = r.decision; }
    $("#fill").style.width = pct(r.approval_probability);
    $("#mark").style.left = pct(r.threshold_used);
    $("#warnings").replaceChildren(...r.warnings.map((w) => el("li", {textContent: w})));
    const top = Math.max(...r.top_factors.map((f) => Math.abs(f.shap_value)), 1e-9);
    $("#factors").replaceChildren(...r.top_factors.map((f) => {
      const bar = el("i", {className: f.shap_value < 0 ? "neg" : ""});
      bar.style.width = (Math.abs(f.shap_value) / top * 50) + "%";
      return el("div", {className:"factor"}, el("span", {textContent: label(f.feature)}), el("div", {className:"half"}, bar),
        el("code", {textContent: (f.shap_value > 0 ? "+" : "") + f.shap_value.toFixed(3)}));
    }));
    $("#whatif").replaceChildren(...others.map((o, i) => el("tr", {},
      el("td", {textContent: options[i][0]}), el("td", {className:"n", textContent: pct(o.approval_probability)}),
      el("td", {className: o.decision === "Approved" ? "yes" : "no", textContent: o.decision === "Approved" ? "Approved" : "Declined"}))));
  } catch (e) {
    if (run === latest) { $("#status").textContent = e.message; $("#result").hidden = true; }
  }
}
form.addEventListener("input", () => { readouts(); clearTimeout(timer); timer = setTimeout(review, 300); });
form.addEventListener("submit", (e) => e.preventDefault());

async function fairness() {
  try {
    const {rows} = await api("/fairness");
    $("#groups").replaceChildren(...rows.map((g) => {
      const bar = el("i"); bar.style.width = pct(g.approval_rate);
      return el("div", {className:"group"}, el("span", {textContent: `${label(g.attribute)}: ${g.group}`}),
        el("div", {}, bar), el("code", {textContent: `${pct(g.approval_rate)} of ${g.applicants}`}));
    }));
  } catch (e) { $("#groups").textContent = e.message; }
}

async function ask(question) {
  const box = $("#answer");
  box.textContent = "Reading the policy…";
  try {
    const r = await api("/ask", {question});
    box.replaceChildren(
      el("p", {textContent: r.answer || "No language model is configured, so here are the closest policy sections."}),
      ...r.sources.map((s) => el("article", {}, el("strong", {textContent: s.section}),
        el("p", {textContent: s.text.split("\n").slice(1).join(" ")}))));
  } catch (e) { box.textContent = e.message; }
}
$("#ask").addEventListener("submit", (e) => { e.preventDefault(); ask(e.target.question.value); });
document.querySelectorAll(".chips button").forEach((b) => b.addEventListener("click", () => {
  $("#ask").question.value = b.textContent; ask(b.textContent);
}));

// Interlocking rings, the security pattern printed on cheques.
const art = $(".guilloche");
for (let i = 0; i < 36; i++) {
  const ring = document.createElementNS("http://www.w3.org/2000/svg", "ellipse");
  Object.entries({cx: 980, cy: 150, rx: 270, ry: 80, transform: `rotate(${i * 5} 980 150)`}).forEach(([k, v]) => ring.setAttribute(k, v));
  art.append(ring);
}
readouts(); review(); fairness();

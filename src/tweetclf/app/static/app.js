/* The interface. Everything the server sends is written with textContent, never as HTML. */
"use strict";
(function () {
  var EXAMPLES = {
    disaster: "Wildfire evacuation ordered for 3,000 residents as flames cross the highway",
    calm: "Just made the best cup of coffee and I am ready for a quiet Sunday",
    metaphor: "Our team crushed it, the crowd went wild and the place was on fire"
  };
  var REASONS = {
    uncertain_band: "the probability is inside the uncertain range",
    no_linguistic_content: "no letters or digits are left after links and mentions are removed",
    mostly_non_ascii_text: "most of the text is not in a script this English model was trained on"
  };
  var WARNINGS = {
    truncated: "The text was longer than the limit and was cut.", control_characters: "The text contains control characters.",
    right_to_left: "The text contains right-to-left script; the model was trained on English.",
    non_ascii_removed: "Some characters outside plain ASCII were removed before scoring.",
    url_only: "Only links and mentions are left after cleaning.", mentions_only: "Only mentions are left after cleaning.",
    symbols_only: "No letters or digits are left after cleaning."
  };

  function $(id) { return document.getElementById(id); }
  function clear(node) { while (node.firstChild) { node.removeChild(node.firstChild); } }
  function el(tag, text, cls) { var n = document.createElement(tag); if (text !== undefined) { n.textContent = text; } if (cls) { n.className = cls; } return n; }
  function pct(x, d) { return (100 * x).toFixed(d === undefined ? 1 : d) + "%"; }
  function show(node, on) { node.hidden = !on; }

  /* ---------- tabs ---------- */
  var tabs = Array.prototype.slice.call(document.querySelectorAll('[role="tab"]'));
  function select(tab) {
    tabs.forEach(function (t) {
      var on = t === tab;
      t.setAttribute("aria-selected", on ? "true" : "false");
      t.tabIndex = on ? 0 : -1;
      show($(t.getAttribute("aria-controls")), on);
    });
    if (tab.id === "tab-about") { loadAbout(); }
  }
  tabs.forEach(function (tab, i) {
    tab.addEventListener("click", function () { select(tab); });
    tab.addEventListener("keydown", function (event) {
      var next = null;
      if (event.key === "ArrowRight") { next = tabs[(i + 1) % tabs.length]; }
      else if (event.key === "ArrowLeft") { next = tabs[(i + tabs.length - 1) % tabs.length]; }
      else if (event.key === "Home") { next = tabs[0]; }
      else if (event.key === "End") { next = tabs[tabs.length - 1]; }
      if (next) { event.preventDefault(); next.focus(); select(next); }
    });
  });

  /* ---------- errors ---------- */
  function describeError(status, body) {
    var e = body && body.error;
    if (e) { return e.message + " (" + e.code + (e.request_id ? ", request " + e.request_id : "") + ")"; }
    return "The service answered with status " + status + ".";
  }
  function showError(node, message) { node.textContent = message; show(node, true); }

  /* ---------- one tweet ---------- */
  var text = $("tweet-text"), button = $("check-button"), counter = $("char-count");
  text.addEventListener("input", function () { counter.textContent = String(text.value.length); });
  document.querySelectorAll("[data-example]").forEach(function (b) {
    b.addEventListener("click", function () { text.value = EXAMPLES[b.getAttribute("data-example")]; counter.textContent = String(text.value.length); text.focus(); submitSingle(); });
  });
  $("clear-button").addEventListener("click", function () {
    text.value = ""; counter.textContent = "0"; show($("result"), false); show($("error-box"), false); $("single-status").textContent = ""; text.focus();
  });
  text.addEventListener("keydown", function (event) { if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) { event.preventDefault(); submitSingle(); } });
  $("single-form").addEventListener("submit", function (event) { event.preventDefault(); submitSingle(); });

  function submitSingle() {
    show($("error-box"), false);
    if (!text.value.trim()) { showError($("error-box"), "Type or paste a tweet first."); show($("result"), false); text.focus(); return; }
    button.disabled = true; $("single-status").textContent = "Checking ...";
    fetch("/explain", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: text.value }) })
      .then(function (r) { return r.json().then(function (b) { return { status: r.status, body: b }; }); })
      .then(function (r) {
        if (r.status !== 200) { show($("result"), false); showError($("error-box"), describeError(r.status, r.body)); $("single-status").textContent = ""; return; }
        renderResult(r.body); $("single-status").textContent = "Done.";
      })
      .catch(function () { show($("result"), false); showError($("error-box"), "The service could not be reached. Check your connection and try again."); $("single-status").textContent = ""; })
      .then(function () { button.disabled = false; });
  }

  function level(value, scale) {
    if (!scale) { return 0; }
    var r = Math.abs(value) / scale;
    return r <= 0.02 ? 0 : Math.min(5, Math.max(1, Math.ceil(r * 5)));
  }

  function renderResult(d) {
    var card = $("result"), isDisaster = d.label === 1, p = d.probability;
    card.setAttribute("data-label", String(d.label));
    var verdict = $("verdict"); verdict.setAttribute("data-label", String(d.label));
    verdict.textContent = isDisaster ? "Disaster" : "Not a disaster";
    var note = $("review-note");
    if (d.decision === "needs_human_review") {
      var why = d.review_reasons.map(function (r) { return REASONS[r] || r; });
      note.textContent = "Needs a person to check: " + why.join("; ") + "."; show(note, true);
    } else { show(note, false); }
    var lo = d.explanation.band_low, hi = d.explanation.band_high;
    var gauge = $("gauge");
    gauge.setAttribute("aria-valuenow", p.toFixed(4)); gauge.setAttribute("aria-valuetext", pct(p) + " probability of a disaster, " + d.band);
    $("gauge-low").style.setProperty("width", (100 * d.threshold) + "%");
    $("gauge-high").style.setProperty("width", (100 * (1 - d.threshold)) + "%");
    $("gauge-band").style.setProperty("left", (100 * lo) + "%"); $("gauge-band").style.setProperty("width", (100 * (hi - lo)) + "%");
    $("gauge-threshold").style.setProperty("left", (100 * d.threshold) + "%");
    $("gauge-value").style.setProperty("left", (100 * p) + "%");
    $("fact-probability").textContent = pct(p);
    $("fact-threshold").textContent = pct(d.threshold, 0) + " (a disaster at or above this)";
    $("fact-band").textContent = d.band === "confident" ? "Confident" : "Uncertain";
    $("fact-range").textContent = pct(lo, 0) + " to " + pct(hi, 0);
    var w = $("warnings"); clear(w);
    d.warnings.forEach(function (x) { w.appendChild(el("li", WARNINGS[x.code] || x.message)); });
    var words = d.explanation.words, scale = 0;
    words.forEach(function (x) { scale = Math.max(scale, Math.abs(x.contribution)); });
    var hl = $("highlight"); clear(hl);
    words.forEach(function (x, i) {
      var lv = level(x.contribution, scale);
      var span = el("span", x.text, lv ? "w " + (x.contribution > 0 ? "w-p" : "w-n") + lv : "w");
      span.title = (x.contribution >= 0 ? "+" : "") + x.contribution.toFixed(2) + " log-odds";
      hl.appendChild(span); if (i < words.length - 1) { hl.appendChild(document.createTextNode(" ")); }
    });
    if (!words.length) { hl.textContent = "No words are left after cleaning."; }
    fillList($("top-disaster"), d.explanation.top_disaster); fillList($("top-calm"), d.explanation.top_not_disaster);
    $("explain-note").textContent = "The three calibrated fits of the model average to the log-odds " + d.explanation.score.toFixed(2) +
      " (a text with no known words would score " + d.explanation.base.toFixed(2) + "). The shaded words add up to the difference.";
    show(card, true);
  }
  function fillList(list, items) {
    clear(list);
    if (!items.length) { list.appendChild(el("li", "none")); return; }
    items.forEach(function (x) { list.appendChild(el("li", x.text + " (" + (x.contribution >= 0 ? "+" : "") + x.contribution.toFixed(2) + ")")); });
  }

  /* ---------- many tweets ---------- */
  function parseCsv(textContent) {
    var rows = [], row = [], field = "", quoted = false, i = 0, c;
    for (; i < textContent.length; i++) {
      c = textContent[i];
      if (quoted) {
        if (c === '"') { if (textContent[i + 1] === '"') { field += '"'; i++; } else { quoted = false; } } else { field += c; }
      } else if (c === '"') { quoted = true; }
      else if (c === ",") { row.push(field); field = ""; }
      else if (c === "\n" || c === "\r") { if (c === "\r" && textContent[i + 1] === "\n") { i++; } row.push(field); field = ""; if (row.length > 1 || row[0] !== "") { rows.push(row); } row = []; }
      else { field += c; }
    }
    if (field !== "" || row.length) { row.push(field); rows.push(row); }
    return rows;
  }
  var downloadUrl = null;
  $("batch-form").addEventListener("submit", function (event) {
    event.preventDefault();
    var file = $("batch-file").files[0], err = $("batch-error"); show(err, false); show($("batch-result"), false);
    if (!file) { showError(err, "Choose a CSV file first."); $("batch-file").focus(); return; }
    var data = new FormData(); data.append("file", file); $("batch-button").disabled = true; $("batch-status").textContent = "Scoring ...";
    fetch("/predict_batch", { method: "POST", body: data })
      .then(function (r) {
        if (r.status !== 200) { return r.json().then(function (b) { showError(err, describeError(r.status, b)); $("batch-status").textContent = ""; }); }
        return r.blob().then(function (blob) {
          return blob.text().then(function (csv) {
            var rows = parseCsv(csv.replace(/^\uFEFF/, "")), head = rows[0], at = {};
            head.forEach(function (h, i) { at[h] = i; });
            var body = rows.slice(1), n = body.length, rejected = 0, review = 0, disaster = 0;
            body.forEach(function (r2) { if (r2[at.status] === "rejected") { rejected++; } if (r2[at.decision] === "needs_human_review") { review++; } if (r2[at.label] === "1") { disaster++; } });
            var tbody = $("batch-summary").querySelector("tbody"); clear(tbody);
            [["Rows scored", n], ["Rejected (not scorable)", rejected], ["Labelled a disaster", disaster], ["Need a person to check", review]].forEach(function (x) {
              var tr = document.createElement("tr"); tr.appendChild(el("th", x[0])); tr.lastChild.setAttribute("scope", "row"); tr.appendChild(el("td", String(x[1]))); tbody.appendChild(tr);
            });
            if (downloadUrl) { URL.revokeObjectURL(downloadUrl); }
            downloadUrl = URL.createObjectURL(new Blob([blob], { type: "text/csv" })); $("batch-download").setAttribute("href", downloadUrl);
            show($("batch-result"), true); $("batch-status").textContent = "Done.";
          });
        });
      })
      .catch(function () { showError(err, "The service could not be reached. Check your connection and try again."); $("batch-status").textContent = ""; })
      .then(function () { $("batch-button").disabled = false; });
  });

  /* ---------- about ---------- */
  var aboutLoaded = false;
  function loadAbout() {
    if (aboutLoaded) { return; }
    fetch("/about").then(function (r) { return r.json(); }).then(function (a) {
      $("limit-rows").textContent = a.limits.max_batch_rows.toLocaleString("en-US");
      $("limit-mb").textContent = (a.limits.max_upload_bytes / 1048576).toFixed(a.limits.max_upload_bytes % 1048576 ? 1 : 0);
      $("about-model").textContent = "Model " + a.model.version + ": " + a.model.estimator + ", calibrated (" + a.model.calibration + "), using " +
        a.model.selected_features.toLocaleString("en-US") + " word and character features. Input: " + a.model.input + ".";
      $("about-decision").textContent = "A tweet is called a disaster when its probability is at least " + pct(a.decision.threshold, 0) +
        ". Probabilities from " + pct(a.decision.band_low, 0) + " to " + pct(a.decision.band_high, 0) + " are uncertain: those tweets are sent to a person instead of being labelled automatically.";
      var tbody = $("about-metrics").querySelector("tbody"); clear(tbody);
      a.metrics.forEach(function (m) {
        var tr = document.createElement("tr"); tr.appendChild(el("th", m.name)); tr.lastChild.setAttribute("scope", "row");
        tr.appendChild(el("td", m.estimate.toFixed(3))); tr.appendChild(el("td", m.ci_low.toFixed(3) + " to " + m.ci_high.toFixed(3))); tbody.appendChild(tr);
      });
      var ul = $("about-limits"); clear(ul); a.limitations.forEach(function (x) { ul.appendChild(el("li", x)); });
      $("about-footer").textContent = "Trained on " + a.data.train_rows.toLocaleString("en-US") + " tweets, tested on " + a.data.test_rows.toLocaleString("en-US") +
        ". These numbers are read from the results file of the model that is running (" + a.results_sha256.slice(0, 12) + ").";
      show($("about-status"), false); show($("about-body"), true); aboutLoaded = true;
    }).catch(function () { $("about-status").textContent = "The information could not be loaded."; });
  }
  loadAbout();
})();

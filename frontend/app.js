"use strict";

/**
 * BriefReady Frontend Application
 * - Communicates solely with the FastAPI backend via JSON.
 * - Never holds API keys and never generates fake AI results.
 * - Validates backend response shape before rendering.
 * - Builds all dynamic DOM safely using textContent / DOM nodes (XSS-safe).
 */

const SAMPLE_INPUTS = {
  detailed: [
    "Hi! We're launching a small specialty coffee roastery in Austin called Pine Street Roasters and need a clean, modern website.",
    "It must include a home page, an about page sharing our roasting story, and a wholesale inquiry form for local cafes.",
    "We need the site to work nicely on phones. We do NOT need a blog or an online store/checkout yet — we'll add e-commerce in phase 2.",
    "We'd like it done pretty soon and keep the cost reasonable. Can you send a proposal?"
  ].join("\n\n"),
  short: "Need a clean modern website for my bakery ASAP."
};

const BRIEF_FIELDS = [
  { id: "brief-project-title", key: "project_title", type: "text", label: "Project Title" },
  { id: "brief-overview", key: "overview", type: "text", label: "Overview" },
  { id: "brief-objectives", key: "objectives", type: "list", label: "Objectives" },
  { id: "brief-target-audience", key: "target_audience", type: "text", label: "Target Audience" },
  { id: "brief-confirmed-scope", key: "confirmed_scope", type: "list", label: "Confirmed Scope" },
  { id: "brief-out-of-scope", key: "out_of_scope", type: "list", label: "Out of Scope / Explicitly Rejected" },
  { id: "brief-deliverables-summary", key: "deliverables_summary", type: "list", label: "Deliverables Summary" },
  { id: "brief-timeline", key: "timeline", type: "text", label: "Timeline / Deadline" },
  { id: "brief-budget", key: "budget", type: "text", label: "Budget" },
  { id: "brief-constraints", key: "constraints_and_preferences", type: "list", label: "Constraints & Preferences" },
  { id: "brief-open-items", key: "open_items", type: "list", label: "Open Items Requiring Confirmation" }
];

const state = {
  health: null,
  lastResult: null,
  generatedBrief: null,
  currentMode: "edit",
  checkedDeliverables: new Set(),
  toastTimer: null,
  quoteElementsByKey: new Map(),
  isAnalysing: false,
  loadingTimers: []
};

const el = {};

document.addEventListener("DOMContentLoaded", () => {
  cacheElements();
  bindEvents();
  updateCounters();
  checkBackendHealth();
});

function cacheElements() {
  const ids = [
    "ai-status-pill",
    "ai-status-label",
    "setup-banner",
    "setup-banner-title",
    "setup-banner-message",
    "setup-steps-list",
    "recheck-health-btn",
    "analyse-form",
    "project-request-input",
    "char-count",
    "word-count",
    "input-error",
    "clear-btn",
    "analyse-btn",
    "analyse-btn-label",
    "error-panel",
    "error-title",
    "error-message",
    "error-steps-list",
    "retry-btn",
    "dismiss-error-btn",
    "loading-panel",
    "loading-title",
    "loading-text",
    "empty-state",
    "results-section",
    "clarity-badge",
    "verification-badge",
    "model-badge",
    "assessment-summary",
    "count-confirmed",
    "count-unclear",
    "count-missing",
    "count-rejected",
    "vague-warning",
    "cannot-determine-list",
    "validation-warnings-box",
    "validation-warnings-summary",
    "validation-warnings-list",
    "scroll-top-btn",
    "confirmed-pill-count",
    "unclear-pill-count",
    "missing-pill-count",
    "rejected-pill-count",
    "confirmed-list",
    "unclear-list",
    "missing-list",
    "rejected-list",
    "original-request-display",
    "copy-original-btn",
    "deliverables-progress",
    "deliverables-list",
    "questions-list",
    "copy-questions-btn",
    "mode-edit-btn",
    "mode-preview-btn",
    "reset-brief-btn",
    "copy-brief-btn",
    "brief-edited-note",
    "brief-editor",
    "brief-preview",
    "toast"
  ];

  for (const id of ids) {
    el[id] = document.getElementById(id);
  }
}

function bindEvents() {
  el["project-request-input"].addEventListener("input", () => {
    updateCounters();
    clearInputError();
  });

  document.querySelectorAll("[data-sample]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sampleKey = btn.getAttribute("data-sample");
      if (SAMPLE_INPUTS[sampleKey]) {
        el["project-request-input"].value = SAMPLE_INPUTS[sampleKey];
        updateCounters();
        clearInputError();
        el["project-request-input"].focus();
        showToast("Sample client request inserted. Click Analyse Project to run the AI.");
      }
    });
  });

  el["clear-btn"].addEventListener("click", () => {
    el["project-request-input"].value = "";
    updateCounters();
    clearInputError();
    hideErrorPanel();
    el["project-request-input"].focus();
  });

  el["analyse-form"].addEventListener("submit", handleAnalyseSubmit);
  el["retry-btn"].addEventListener("click", () => {
    if (state.isAnalysing) return;
    hideErrorPanel();
    runAnalysis();
  });
  el["dismiss-error-btn"].addEventListener("click", hideErrorPanel);

  el["recheck-health-btn"].addEventListener("click", () => checkBackendHealth(true));
  el["ai-status-pill"].addEventListener("click", () => {
    checkBackendHealth(true);
    if (!el["setup-banner"].classList.contains("hidden")) {
      el["setup-banner"].scrollIntoView({ behavior: "smooth", block: "center" });
    }
  });

  el["scroll-top-btn"].addEventListener("click", () => {
    el["project-request-input"].scrollIntoView({ behavior: "smooth", block: "center" });
    el["project-request-input"].focus();
  });

  el["copy-original-btn"].addEventListener("click", () => {
    if (!state.lastResult) return;
    copyText(state.lastResult.original_request, "Original request copied.");
  });

  el["copy-questions-btn"].addEventListener("click", handleCopyQuestions);
  el["copy-brief-btn"].addEventListener("click", handleCopyBrief);
  el["reset-brief-btn"].addEventListener("click", handleResetBrief);

  el["mode-edit-btn"].addEventListener("click", () => setBriefMode("edit"));
  el["mode-preview-btn"].addEventListener("click", () => setBriefMode("preview"));

  for (const field of BRIEF_FIELDS) {
    const input = document.getElementById(field.id);
    if (input) {
      input.addEventListener("input", () => {
        updateTbcIndicator(field.id);
        checkIfBriefEdited();
        if (state.currentMode === "preview") {
          renderBriefPreview();
        }
      });
    }
  }
}

/* -------------------------------------------------------------------------
 * Backend Health Check
 * ---------------------------------------------------------------------- */

async function checkBackendHealth(showFeedback = false) {
  setStatusPill("checking", "Checking backend…");
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`Health check returned HTTP ${response.status}`);
    }
    const data = await response.json();
    state.health = data;

    if (data.ai_configured) {
      setStatusPill("ready", `Gemini ready · ${data.model}`);
      el["setup-banner"].classList.add("hidden");
      if (showFeedback) showToast("Backend and Gemini API key are configured.");
    } else {
      setStatusPill("warning", "API setup required");
      showSetupBanner(
        "Gemini API key not configured yet",
        data.setup_message ||
          "Add your real GEMINI_API_KEY to the backend .env file and restart the server.",
        Array.isArray(data.setup_steps) ? data.setup_steps : []
      );
      if (showFeedback) showToast("API key is still missing on the backend.");
    }
  } catch (err) {
    state.health = null;
    setStatusPill("error", "Backend unreachable");
    showSetupBanner(
      "Cannot reach the BriefReady backend",
      "Make sure the FastAPI server is running (`uvicorn backend.main:app --reload`) and open http://127.0.0.1:8000 in your browser.",
      []
    );
    if (showFeedback) showToast("Could not connect to the backend server.");
  }
}

function setStatusPill(variant, label) {
  const pill = el["ai-status-pill"];
  pill.className = "status-pill";
  if (variant === "ready") pill.classList.add("status-ready");
  else if (variant === "warning") pill.classList.add("status-warning");
  else if (variant === "error") pill.classList.add("status-error");
  else pill.classList.add("status-checking");
  el["ai-status-label"].textContent = label;
}

function showSetupBanner(title, message, steps) {
  el["setup-banner-title"].textContent = title;
  el["setup-banner-message"].textContent = message;
  populateList(el["setup-steps-list"], steps);
  el["setup-banner"].classList.remove("hidden");
}

/* -------------------------------------------------------------------------
 * Input Validation & Analysis Request
 * ---------------------------------------------------------------------- */

function updateCounters() {
  const text = el["project-request-input"].value;
  const charCount = text.length;
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  el["char-count"].textContent = `${charCount.toLocaleString()} / 20,000 characters`;
  el["word-count"].textContent = `${words.toLocaleString()} ${words === 1 ? "word" : "words"}`;
}

function showInputError(message) {
  el["input-error"].textContent = message;
  el["input-error"].classList.remove("hidden");
}

function clearInputError() {
  el["input-error"].textContent = "";
  el["input-error"].classList.add("hidden");
}

function handleAnalyseSubmit(event) {
  event.preventDefault();
  if (state.isAnalysing) return;
  runAnalysis();
}

async function runAnalysis() {
  // Guard against duplicate simultaneous requests (double-clicks, rapid Enter, Retry).
  if (state.isAnalysing) return;

  const raw = el["project-request-input"].value.trim();
  if (!raw) {
    showInputError("Please paste a client project request before clicking Analyse Project.");
    el["project-request-input"].focus();
    return;
  }

  state.isAnalysing = true;
  clearInputError();
  hideErrorPanel();
  setLoadingState(true);

  try {
    const response = await fetch("/api/analyse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project_request: raw })
    });

    const data = await safeReadJson(response);

    if (!response.ok) {
      const errorInfo = extractErrorInfo(data, response.status);
      showErrorPanel(errorInfo.title, errorInfo.message, errorInfo.steps);
      if (errorInfo.code === "API_KEY_NOT_CONFIGURED") {
        setStatusPill("warning", "API setup required");
        showSetupBanner(
          "Gemini API key not configured yet",
          errorInfo.message,
          errorInfo.steps
        );
      }
      return;
    }

    if (!isValidAnalysisResponse(data)) {
      showErrorPanel(
        "Unexpected server response",
        "The response did not match the expected BriefReady format, so it was blocked instead of displaying incomplete data.",
        []
      );
      return;
    }

    state.lastResult = data;
    state.generatedBrief = deepClone(data.project_brief);
    state.checkedDeliverables = new Set();

    renderResults(data);
    el["empty-state"].classList.add("hidden");
    el["results-section"].classList.remove("hidden");
    el["results-section"].scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    showErrorPanel(
      "Connection error",
      "Could not reach the BriefReady backend. Your project request is still intact — check that the Python server is running on http://127.0.0.1:8000 and click Try again.",
      []
    );
  } finally {
    state.isAnalysing = false;
    setLoadingState(false);
  }
}

async function safeReadJson(response) {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

function extractErrorInfo(data, status) {
  if (data && typeof data === "object") {
    if (data.error_code === "API_KEY_NOT_CONFIGURED") {
      return {
        code: data.error_code,
        title: "Gemini API key not configured yet",
        message:
          data.message ||
          "Add your Gemini API key to the backend `.env` file and restart the server.",
        steps: Array.isArray(data.setup_steps) ? data.setup_steps : []
      };
    }

    if (data.detail && typeof data.detail === "object" && !Array.isArray(data.detail)) {
      const code = data.detail.error_code || "ERROR";
      const titleMap = {
        AI_TEMPORARILY_UNAVAILABLE: "Gemini is temporarily unavailable",
        AI_RATE_LIMITED: "Gemini rate limit reached",
        AI_NETWORK_ERROR: "Temporary connection issue",
        AI_AUTH_ERROR: "Gemini API key rejected",
        AI_MODEL_NOT_FOUND: "Configured Gemini model not found",
        AI_INVALID_REQUEST: "Could not process request",
        AI_INVALID_OUTPUT: "AI returned an unexpected format"
      };
      const defaultTitle = status >= 500 ? "AI analysis failed" : "Please check your request";
      return {
        code,
        title: titleMap[code] || defaultTitle,
        message: data.detail.message || "An error occurred while analysing the request.",
        steps: []
      };
    }

    if (Array.isArray(data.detail) && data.detail.length > 0 && data.detail[0].msg) {
      const cleanedMsg = String(data.detail[0].msg).replace(/^Value error,\s*/i, "");
      return {
        code: "VALIDATION_ERROR",
        title: "Invalid project request",
        message: cleanedMsg,
        steps: []
      };
    }

    if (typeof data.message === "string") {
      return {
        code: data.error_code || "ERROR",
        title: "Could not analyse project",
        message: data.message,
        steps: []
      };
    }
  }

  return {
    code: "HTTP_ERROR",
    title: "Could not analyse project",
    message: `The server returned an unexpected error (HTTP ${status}). Please try again.`,
    steps: []
  };
}

function clearLoadingTimers() {
  for (const timerId of state.loadingTimers) {
    clearTimeout(timerId);
  }
  state.loadingTimers = [];
}

function setLoadingMessages(title, text) {
  if (el["loading-title"]) el["loading-title"].textContent = title;
  if (el["loading-text"]) el["loading-text"].textContent = text;
}

function setLoadingState(loading) {
  const btn = el["analyse-btn"];
  const spinner = btn.querySelector(".btn-spinner");
  btn.disabled = loading;
  btn.setAttribute("aria-busy", String(loading));
  el["clear-btn"].disabled = loading;
  el["retry-btn"].disabled = loading;
  document.querySelectorAll("[data-sample]").forEach((sampleBtn) => {
    sampleBtn.disabled = loading;
  });

  spinner.classList.toggle("hidden", !loading);
  el["analyse-btn-label"].textContent = loading ? "Analysing…" : "Analyse Project";
  el["loading-panel"].classList.toggle("hidden", !loading);

  clearLoadingTimers();
  if (loading) {
    setLoadingMessages(
      "Analysing client request…",
      "Extracting confirmed facts, flagging ambiguities and missing decisions, and verifying every evidence quotation against the original text."
    );
    state.loadingTimers.push(
      setTimeout(() => {
        if (!state.isAnalysing) return;
        el["analyse-btn-label"].textContent = "Retrying if busy…";
        setLoadingMessages(
          "Still working — retrying if Gemini is busy…",
          "Temporary high demand is common. BriefReady automatically retries up to 3 attempts with backoff while keeping your request safe."
        );
      }, 4500),
      setTimeout(() => {
        if (!state.isAnalysing) return;
        setLoadingMessages(
          "Waiting for Gemini to respond…",
          "This is taking a little longer than usual due to temporary service load. If all retries fail, your original request stays intact so you can click Try again."
        );
      }, 10000)
    );
    el["empty-state"].classList.add("hidden");
  } else if (!state.lastResult) {
    el["empty-state"].classList.remove("hidden");
  }
}

function showErrorPanel(title, message, steps) {
  el["error-title"].textContent = title;
  el["error-message"].textContent = message;
  populateList(el["error-steps-list"], steps);
  el["error-panel"].classList.remove("hidden");
}

function hideErrorPanel() {
  el["error-panel"].classList.add("hidden");
}

/* -------------------------------------------------------------------------
 * Defensive Client-Side Response Validation
 * ---------------------------------------------------------------------- */

function isValidAnalysisResponse(data) {
  if (!data || typeof data !== "object") return false;
  if (typeof data.original_request !== "string") return false;
  if (!data.input_assessment || typeof data.input_assessment !== "object") return false;
  if (!data.project_brief || typeof data.project_brief !== "object") return false;
  if (!Array.isArray(data.confirmed)) return false;
  if (!Array.isArray(data.unclear)) return false;
  if (!Array.isArray(data.missing)) return false;
  if (!Array.isArray(data.explicitly_rejected)) return false;
  if (!Array.isArray(data.deliverables_checklist)) return false;
  if (!Array.isArray(data.client_questions)) return false;
  return true;
}

/* -------------------------------------------------------------------------
 * Rendering Results
 * ---------------------------------------------------------------------- */

/**
 * Pure, XSS-safe defense-in-depth decoder for stray HTML entities in AI text.
 * Uses regex + String.fromCodePoint only (never innerHTML / DOMParser).
 * Never call this on `original_request` or verified `evidence_quote` slices.
 */
const NAMED_ENTITY_MAP = {
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
  nbsp: " ",
  ndash: "–",
  mdash: "—",
  lsquo: "‘",
  rsquo: "’",
  ldquo: "“",
  rdquo: "”",
  hellip: "…"
};

function decodePlainEntities(value) {
  if (typeof value !== "string" || !value.includes("&")) return value;
  let cleaned = value;
  for (let pass = 0; pass < 5; pass++) {
    const next = cleaned.replace(
      /&(?:#(\d+);?|#[xX]([0-9a-fA-F]+);?|([a-zA-Z]+);)/g,
      (match, dec, hex, named) => {
        if (dec !== undefined) {
          const code = Number.parseInt(dec, 10);
          return code >= 0 && code <= 0x10ffff ? String.fromCodePoint(code) : match;
        }
        if (hex !== undefined) {
          const code = Number.parseInt(hex, 16);
          return code >= 0 && code <= 0x10ffff ? String.fromCodePoint(code) : match;
        }
        const key = String(named || "").toLowerCase();
        return Object.prototype.hasOwnProperty.call(NAMED_ENTITY_MAP, key)
          ? NAMED_ENTITY_MAP[key]
          : match;
      }
    );
    if (next === cleaned) break;
    cleaned = next;
  }
  return cleaned.replace(/\u00a0/g, " ");
}

function sanitizeAiResponseForDisplay(data) {
  const skip = new Set(["original_request", "evidence_quote"]);
  const walk = (value, key) => {
    if (skip.has(key)) return value;
    if (typeof value === "string") return decodePlainEntities(value).trim();
    if (Array.isArray(value)) return value.map((item) => walk(item, ""));
    if (value && typeof value === "object") {
      const out = {};
      for (const [k, v] of Object.entries(value)) {
        out[k] = walk(v, k);
      }
      return out;
    }
    return value;
  };
  return walk(data, "");
}

function renderResults(data) {
  const cleanData = sanitizeAiResponseForDisplay(data);
  renderSummary(cleanData);
  renderConfirmed(cleanData.confirmed);
  renderUnclear(cleanData.unclear);
  renderMissing(cleanData.missing);
  renderRejected(cleanData.explicitly_rejected);
  renderOriginalRequest(cleanData);
  renderDeliverables(cleanData.deliverables_checklist);
  renderQuestions(cleanData.client_questions);
  populateBriefEditor(cleanData.project_brief);
  setBriefMode("edit");
}

function renderSummary(data) {
  const { input_assessment: assessment, quote_verification: qv } = data;
  const clarity = String(assessment.clarity_score || "low").toLowerCase();

  el["clarity-badge"].textContent = `Clarity: ${capitalize(clarity)}`;
  el["clarity-badge"].className = "badge";
  if (clarity === "high") el["clarity-badge"].classList.add("badge-verified");
  else if (clarity === "medium") el["clarity-badge"].classList.add("badge-amber");
  else el["clarity-badge"].classList.add("badge-rejected");

  const checked = qv?.total_quotes_checked ?? 0;
  const verified = qv?.verified_quotes ?? 0;
  const adjusted = qv?.downgraded_or_removed ?? 0;
  el["verification-badge"].className = "badge";
  if (checked === 0) {
    el["verification-badge"].textContent = "No quotes to verify";
    el["verification-badge"].classList.add("badge-neutral");
  } else if (adjusted > 0) {
    el["verification-badge"].textContent =
      `${verified} / ${checked} quotes verified · ${adjusted} adjusted`;
    el["verification-badge"].classList.add("badge-amber");
  } else {
    el["verification-badge"].textContent =
      `${verified} / ${checked} quotes verified verbatim`;
    el["verification-badge"].classList.add("badge-verified");
  }

  el["model-badge"].textContent = data.model_used || "Gemini";
  el["assessment-summary"].textContent = assessment.summary || "";

  el["count-confirmed"].textContent = String(data.confirmed.length);
  el["count-unclear"].textContent = String(data.unclear.length);
  el["count-missing"].textContent = String(data.missing.length);
  el["count-rejected"].textContent = String(data.explicitly_rejected.length);

  // Short/vague warning callout
  const undetermined = Array.isArray(assessment.cannot_be_determined)
    ? assessment.cannot_be_determined
    : [];
  if (assessment.is_too_short_or_vague) {
    populateList(el["cannot-determine-list"], undetermined);
    el["vague-warning"].classList.remove("hidden");
  } else {
    el["vague-warning"].classList.add("hidden");
  }

  // Validation warnings & structured quote verification adjustments
  const warnings = Array.isArray(data.validation_warnings) ? data.validation_warnings : [];
  const adjustments = Array.isArray(qv?.adjustments) ? qv.adjustments : [];
  const warningsBox = el["validation-warnings-box"];
  const warningsList = el["validation-warnings-list"];
  clearElement(warningsList);

  if (adjustments.length > 0 || warnings.length > 0) {
    const count = adjustments.length > 0 ? adjustments.length : warnings.length;
    el["validation-warnings-summary"].textContent =
      adjustments.length > 0
        ? `Quote verification details: ${count} ${count === 1 ? "item" : "items"} adjusted or excluded`
        : `Backend validation made ${count} ${count === 1 ? "adjustment" : "adjustments"} to protect accuracy`;

    const actionLabels = {
      moved_to_unclear: "Moved to Unclear",
      quote_removed: "Quote removed",
      excluded: "Excluded",
      downgraded_to_tbc: "Downgraded to To be confirmed"
    };
    const sectionLabels = {
      confirmed: "Confirmed",
      unclear: "Unclear",
      explicitly_rejected: "Rejected",
      deliverable: "Deliverable"
    };

    adjustments.forEach((adj) => {
      const li = document.createElement("li");
      li.className = "adjustment-item";

      const meta = document.createElement("div");
      meta.className = "adjustment-meta";
      meta.appendChild(
        createBadge(sectionLabels[adj.section] || adj.section || "Item", "badge-neutral")
      );
      meta.appendChild(
        createBadge(actionLabels[adj.action] || "Adjusted", "badge-amber")
      );

      const title = document.createElement("strong");
      title.className = "adjustment-title";
      title.textContent = adj.item || "Unnamed item";

      const reason = document.createElement("p");
      reason.className = "adjustment-reason";
      reason.textContent = adj.reason || "Quote could not be verified verbatim.";

      li.append(meta, title, reason);

      if (adj.submitted_quote) {
        const quote = document.createElement("p");
        quote.className = "adjustment-quote";
        quote.textContent = `Submitted quote: “${adj.submitted_quote}”`;
        li.appendChild(quote);
      }

      warningsList.appendChild(li);
    });

    // Show non-adjustment informational warnings (e.g. short input, entity decoding).
    const adjustedItems = new Set(adjustments.map((a) => String(a.item || "")));
    warnings.forEach((text) => {
      const covered =
        adjustments.length > 0 &&
        Array.from(adjustedItems).some((item) => item && text.includes(`"${item}"`));
      if (covered) return;
      const li = document.createElement("li");
      li.textContent = text;
      warningsList.appendChild(li);
    });

    warningsList.classList.remove("hidden");
    warningsBox.classList.remove("hidden");
    // Auto-expand when any quote failed verification so discrepancies are transparent.
    warningsBox.open = adjustments.length > 0 || adjusted > 0;
  } else {
    warningsBox.open = false;
    warningsBox.classList.add("hidden");
  }
}

function renderConfirmed(items) {
  el["confirmed-pill-count"].textContent = String(items.length);
  const container = el["confirmed-list"];
  clearElement(container);

  if (items.length === 0) {
    container.appendChild(
      createEmptyNote(
        "No explicit requirements with verified quotes could be confirmed from this request."
      )
    );
    return;
  }

  items.forEach((item, index) => {
    const card = document.createElement("div");
    card.className = "finding-item";

    const meta = document.createElement("div");
    meta.className = "finding-meta";
    meta.appendChild(createBadge(item.category || "Requirement", "badge-subtle"));
    meta.appendChild(createBadge("Verified quote", "badge-verified"));

    const title = document.createElement("h3");
    title.className = "finding-title";
    title.textContent = item.requirement;

    card.append(meta, title);

    if (item.evidence_quote) {
      card.appendChild(createQuoteButton(item.evidence_quote, "confirmed"));
    }

    container.appendChild(card);
  });
}

function renderUnclear(items) {
  el["unclear-pill-count"].textContent = String(items.length);
  const container = el["unclear-list"];
  clearElement(container);

  if (items.length === 0) {
    container.appendChild(
      createEmptyNote("No vague or ambiguous statements were flagged.")
    );
    return;
  }

  items.forEach((item, index) => {
    const card = document.createElement("div");
    card.className = "finding-item";

    const meta = document.createElement("div");
    meta.className = "finding-meta";
    meta.appendChild(createBadge("Needs clarification", "badge-amber"));
    if (item.quote_verified) {
      meta.appendChild(createBadge("Quote matched", "badge-neutral"));
    }

    const title = document.createElement("h3");
    title.className = "finding-title";
    title.textContent = item.statement;

    const why = createLabeledDetail("Why unclear:", item.explanation);
    const needed = createLabeledDetail("Clarify:", item.clarification_needed);

    card.append(meta, title, why, needed);

    if (item.evidence_quote) {
      card.appendChild(createQuoteButton(item.evidence_quote, "unclear"));
    }

    container.appendChild(card);
  });
}

function renderMissing(items) {
  el["missing-pill-count"].textContent = String(items.length);
  const container = el["missing-list"];
  clearElement(container);

  if (items.length === 0) {
    container.appendChild(
      createEmptyNote("No major missing decisions were identified.")
    );
    return;
  }

  items.forEach((item) => {
    const card = document.createElement("div");
    card.className = "finding-item";

    const meta = document.createElement("div");
    meta.className = "finding-meta";
    meta.appendChild(createPriorityBadge(item.priority));
    meta.appendChild(createBadge("Not specified", "badge-neutral"));

    const title = document.createElement("h3");
    title.className = "finding-title";
    title.textContent = item.topic;

    const desc = document.createElement("p");
    desc.className = "finding-detail";
    desc.textContent = item.description;

    const impact = createLabeledDetail("Why it matters:", item.impact);

    card.append(meta, title, desc, impact);
    container.appendChild(card);
  });
}

function renderRejected(items) {
  el["rejected-pill-count"].textContent = String(items.length);
  const container = el["rejected-list"];
  clearElement(container);

  if (items.length === 0) {
    const note = document.createElement("p");
    note.className = "empty-column-note";
    note.textContent =
      "No requirements were explicitly rejected or excluded in this client request. Unmentioned items appear under Missing above.";
    container.appendChild(note);
    return;
  }

  items.forEach((item, index) => {
    const card = document.createElement("div");
    card.className = "rejected-item";

    const title = document.createElement("h3");
    title.className = "rejected-item-title";
    title.textContent = item.item;
    card.appendChild(title);

    if (item.notes) {
      const notes = document.createElement("p");
      notes.className = "rejected-item-notes";
      notes.textContent = item.notes;
      card.appendChild(notes);
    }

    if (item.evidence_quote) {
      card.appendChild(createQuoteButton(item.evidence_quote, "rejected"));
    }

    container.appendChild(card);
  });
}

/* -------------------------------------------------------------------------
 * Original Request Highlighting (XSS-safe range builder)
 * ---------------------------------------------------------------------- */

function renderOriginalRequest(data) {
  const container = el["original-request-display"];
  clearElement(container);
  state.quoteElementsByKey.clear();

  const text = data.original_request;
  const ranges = [];

  const collect = (items, kind) => {
    items.forEach((item, index) => {
      const quote = item.evidence_quote;
      if (!quote || !item.quote_verified) return;
      const start = text.indexOf(quote);
      if (start === -1) return;
      ranges.push({
        start,
        end: start + quote.length,
        kind,
        quote,
        key: `${kind}-${index}`
      });
    });
  };

  // Priority order when resolving overlapping quotes: confirmed > rejected > unclear.
  collect(data.confirmed, "confirmed");
  collect(data.explicitly_rejected, "rejected");
  collect(data.unclear, "unclear");

  ranges.sort((a, b) => a.start - b.start || b.end - a.end);

  const nonOverlapping = [];
  let cursor = 0;
  for (const r of ranges) {
    if (r.start >= cursor) {
      nonOverlapping.push(r);
      cursor = r.end;
    }
  }

  let pos = 0;
  for (const r of nonOverlapping) {
    if (r.start > pos) {
      container.appendChild(document.createTextNode(text.slice(pos, r.start)));
    }
    const mark = document.createElement("mark");
    mark.className = `quote-mark quote-mark-${r.kind}`;
    mark.textContent = text.slice(r.start, r.end);
    mark.title = `Highlighted ${r.kind} quote`;
    container.appendChild(mark);
    state.quoteElementsByKey.set(r.quote, mark);
    pos = r.end;
  }

  if (pos < text.length) {
    container.appendChild(document.createTextNode(text.slice(pos)));
  }
}

function jumpToQuote(quoteText) {
  const section = document.getElementById("original-section");
  section.scrollIntoView({ behavior: "smooth", block: "center" });

  // Clear previous active ring
  el["original-request-display"]
    .querySelectorAll(".quote-mark-active")
    .forEach((node) => node.classList.remove("quote-mark-active"));

  const mark = state.quoteElementsByKey.get(quoteText);
  if (mark) {
    mark.classList.add("quote-mark-active");
    setTimeout(() => mark.classList.remove("quote-mark-active"), 2400);
  }
}

/* -------------------------------------------------------------------------
 * Deliverables Checklist & Client Questions
 * ---------------------------------------------------------------------- */

function renderDeliverables(items) {
  const list = el["deliverables-list"];
  clearElement(list);

  if (items.length === 0) {
    const empty = document.createElement("li");
    empty.className = "empty-column-note";
    empty.textContent = "No specific deliverables could be determined yet (To be confirmed).";
    list.appendChild(empty);
    updateDeliverablesProgress(0);
    return;
  }

  const confirmedItems = [];
  const pendingItems = [];
  items.forEach((item, index) => {
    if (item.status === "confirmed") {
      confirmedItems.push({ item, index });
    } else {
      pendingItems.push({ item, index });
    }
  });

  const appendGroupHeader = (labelText, count, modifierClass) => {
    const header = document.createElement("li");
    header.className = `checklist-group-header ${modifierClass}`;
    header.setAttribute("role", "presentation");
    const title = document.createElement("span");
    title.textContent = labelText;
    const badge = createBadge(String(count), "badge-neutral");
    header.append(title, badge);
    list.appendChild(header);
  };

  const appendDeliverableItem = ({ item, index }) => {
    const li = document.createElement("li");
    li.className = "checklist-item";

    const checkboxId = `deliverable-check-${index}`;
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.id = checkboxId;
    checkbox.className = "checklist-checkbox";
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) {
        state.checkedDeliverables.add(index);
        li.classList.add("is-checked");
      } else {
        state.checkedDeliverables.delete(index);
        li.classList.remove("is-checked");
      }
      updateDeliverablesProgress(items.length);
    });

    const content = document.createElement("div");
    content.className = "checklist-content";

    const top = document.createElement("div");
    top.className = "checklist-top";

    const label = document.createElement("label");
    label.htmlFor = checkboxId;
    label.className = "checklist-title";
    label.textContent = item.item;

    const isConfirmed = item.status === "confirmed";
    const statusBadge = createBadge(
      isConfirmed ? "Confirmed" : "Pending confirmation",
      isConfirmed ? "badge-verified" : "badge-amber"
    );

    top.append(label, statusBadge);
    content.appendChild(top);

    if (item.notes) {
      const note = document.createElement("p");
      note.className = "checklist-note";
      note.textContent = item.notes;
      content.appendChild(note);
    } else if (!isConfirmed) {
      const note = document.createElement("p");
      note.className = "checklist-note";
      note.textContent = "Not agreed scope yet — confirm with the client before committing.";
      content.appendChild(note);
    }

    if (item.evidence_quote && item.quote_verified) {
      content.appendChild(
        createQuoteButton(item.evidence_quote, isConfirmed ? "confirmed" : "unclear")
      );
    }

    li.append(checkbox, content);
    list.appendChild(li);
  };

  if (confirmedItems.length > 0) {
    appendGroupHeader("Confirmed deliverables", confirmedItems.length, "group-confirmed");
    confirmedItems.forEach(appendDeliverableItem);
  }

  if (pendingItems.length > 0) {
    appendGroupHeader(
      "Pending confirmation (not yet agreed scope)",
      pendingItems.length,
      "group-pending"
    );
    pendingItems.forEach(appendDeliverableItem);
  }

  updateDeliverablesProgress(items.length);
}

function updateDeliverablesProgress(total) {
  el["deliverables-progress"].textContent = `${state.checkedDeliverables.size} / ${total} checked`;
}

function renderQuestions(items) {
  const list = el["questions-list"];
  clearElement(list);

  if (items.length === 0) {
    const empty = document.createElement("li");
    empty.className = "empty-column-note";
    empty.textContent = "No follow-up client questions were generated.";
    list.appendChild(empty);
    return;
  }

  items.forEach((item) => {
    const li = document.createElement("li");
    li.className = "question-item";

    const meta = document.createElement("div");
    meta.className = "question-meta";
    meta.appendChild(createPriorityBadge(item.priority));

    if (item.topic) {
      const topic = document.createElement("span");
      topic.className = "question-topic";
      topic.textContent = item.topic;
      meta.appendChild(topic);
    }

    const q = document.createElement("p");
    q.className = "question-text";
    q.textContent = item.question;

    li.append(meta, q);

    if (item.reason) {
      const reason = document.createElement("p");
      reason.className = "question-reason";
      reason.textContent = `Why ask: ${item.reason}`;
      li.appendChild(reason);
    }

    list.appendChild(li);
  });
}

/* -------------------------------------------------------------------------
 * Editable Project Brief
 * ---------------------------------------------------------------------- */

function populateBriefEditor(brief) {
  for (const field of BRIEF_FIELDS) {
    const input = document.getElementById(field.id);
    if (!input) continue;
    const value = brief[field.key];
    if (field.type === "list") {
      input.value = Array.isArray(value) ? value.join("\n") : String(value || "To be confirmed");
    } else {
      input.value = typeof value === "string" && value.trim() ? value : "To be confirmed";
    }
    updateTbcIndicator(field.id);
  }
  el["brief-edited-note"].classList.add("hidden");
}

function readCurrentBriefFromEditor() {
  const brief = {};
  for (const field of BRIEF_FIELDS) {
    const input = document.getElementById(field.id);
    const raw = input ? input.value.trim() : "";
    if (field.type === "list") {
      const lines = raw
        .split(/\r?\n/)
        .map((line) => line.replace(/^[-*•]\s*/, "").trim())
        .filter(Boolean);
      brief[field.key] = lines.length > 0 ? lines : [
        field.key === "out_of_scope" ? "None explicitly stated" : "To be confirmed"
      ];
    } else {
      brief[field.key] = raw || "To be confirmed";
    }
  }
  return brief;
}

function updateTbcIndicator(fieldId) {
  const input = document.getElementById(fieldId);
  const tag = document.querySelector(`[data-tbc-for="${fieldId}"]`);
  if (!input) return;
  const isTbc = /\bto be confirmed\b/i.test(input.value);
  input.classList.toggle("is-tbc", isTbc);
  if (tag) {
    tag.classList.toggle("hidden", !isTbc);
  }
}

function checkIfBriefEdited() {
  if (!state.generatedBrief) return;
  const current = readCurrentBriefFromEditor();
  const changed = JSON.stringify(current) !== JSON.stringify(normalizeBriefForCompare(state.generatedBrief));
  el["brief-edited-note"].classList.toggle("hidden", !changed);
}

function normalizeBriefForCompare(brief) {
  const out = {};
  for (const field of BRIEF_FIELDS) {
    const val = brief[field.key];
    if (field.type === "list") {
      const lines = Array.isArray(val)
        ? val.map((x) => String(x).trim()).filter(Boolean)
        : [];
      out[field.key] = lines.length > 0 ? lines : [
        field.key === "out_of_scope" ? "None explicitly stated" : "To be confirmed"
      ];
    } else {
      out[field.key] = String(val || "").trim() || "To be confirmed";
    }
  }
  return out;
}

function setBriefMode(mode) {
  state.currentMode = mode;
  const isEdit = mode === "edit";

  el["mode-edit-btn"].classList.toggle("active", isEdit);
  el["mode-edit-btn"].setAttribute("aria-selected", String(isEdit));
  el["mode-preview-btn"].classList.toggle("active", !isEdit);
  el["mode-preview-btn"].setAttribute("aria-selected", String(!isEdit));

  el["brief-editor"].classList.toggle("hidden", !isEdit);
  el["brief-preview"].classList.toggle("hidden", isEdit);

  if (!isEdit) {
    renderBriefPreview();
  }
}

function renderBriefPreview() {
  const brief = readCurrentBriefFromEditor();
  const container = el["brief-preview"];
  clearElement(container);

  const title = document.createElement("h3");
  title.className = "preview-title";
  title.textContent = brief.project_title;
  if (/\bto be confirmed\b/i.test(brief.project_title)) {
    title.classList.add("preview-tbc");
  }
  container.appendChild(title);

  container.appendChild(createPreviewTextSection("Overview", brief.overview));

  const row1 = document.createElement("div");
  row1.className = "preview-grid-2";
  row1.append(
    createPreviewListSection("Objectives", brief.objectives),
    createPreviewTextSection("Target audience", brief.target_audience)
  );
  container.appendChild(row1);

  const row2 = document.createElement("div");
  row2.className = "preview-grid-2";
  row2.append(
    createPreviewListSection("Confirmed scope", brief.confirmed_scope),
    createPreviewListSection("Out of scope / explicitly rejected", brief.out_of_scope)
  );
  container.appendChild(row2);

  const row3 = document.createElement("div");
  row3.className = "preview-grid-2";
  row3.append(
    createPreviewListSection("Deliverables summary", brief.deliverables_summary),
    createPreviewListSection("Constraints & preferences", brief.constraints_and_preferences)
  );
  container.appendChild(row3);

  const row4 = document.createElement("div");
  row4.className = "preview-grid-2";
  row4.append(
    createPreviewTextSection("Timeline / deadline", brief.timeline),
    createPreviewTextSection("Budget", brief.budget)
  );
  container.appendChild(row4);

  container.appendChild(
    createPreviewListSection("Open items requiring confirmation", brief.open_items)
  );
}

function createPreviewTextSection(heading, value) {
  const section = document.createElement("div");
  section.className = "preview-section";
  const h4 = document.createElement("h4");
  h4.textContent = heading;
  const p = document.createElement("p");
  p.textContent = value;
  if (/\bto be confirmed\b/i.test(value)) {
    p.classList.add("preview-tbc");
  }
  section.append(h4, p);
  return section;
}

function createPreviewListSection(heading, items) {
  const section = document.createElement("div");
  section.className = "preview-section";
  const h4 = document.createElement("h4");
  h4.textContent = heading;
  const ul = document.createElement("ul");
  items.forEach((entry) => {
    const li = document.createElement("li");
    li.textContent = entry;
    if (/\bto be confirmed\b/i.test(entry)) {
      li.classList.add("preview-tbc");
    }
    ul.appendChild(li);
  });
  section.append(h4, ul);
  return section;
}

function handleResetBrief() {
  if (!state.generatedBrief) return;
  populateBriefEditor(state.generatedBrief);
  if (state.currentMode === "preview") renderBriefPreview();
  showToast("Project brief reset to the original generated draft.");
}

function formatBriefAsText(brief) {
  const listBlock = (items) => items.map((i) => `- ${i}`).join("\n");
  return [
    `PROJECT BRIEF: ${brief.project_title}`,
    "Generated with BriefReady — Clarity Before Commitment.",
    "",
    "1. OVERVIEW",
    brief.overview,
    "",
    "2. OBJECTIVES",
    listBlock(brief.objectives),
    "",
    "3. TARGET AUDIENCE",
    brief.target_audience,
    "",
    "4. CONFIRMED SCOPE",
    listBlock(brief.confirmed_scope),
    "",
    "5. OUT OF SCOPE / EXPLICITLY REJECTED",
    listBlock(brief.out_of_scope),
    "",
    "6. DELIVERABLES SUMMARY",
    listBlock(brief.deliverables_summary),
    "",
    "7. TIMELINE / DEADLINE",
    brief.timeline,
    "",
    "8. BUDGET",
    brief.budget,
    "",
    "9. CONSTRAINTS & PREFERENCES",
    listBlock(brief.constraints_and_preferences),
    "",
    "10. OPEN ITEMS REQUIRING CONFIRMATION",
    listBlock(brief.open_items)
  ].join("\n");
}

function handleCopyBrief() {
  const brief = readCurrentBriefFromEditor();
  copyText(formatBriefAsText(brief), "Project brief copied to clipboard.");
}

function handleCopyQuestions() {
  if (!state.lastResult || state.lastResult.client_questions.length === 0) return;
  const lines = [
    "Questions to confirm before we begin:",
    "",
    ...state.lastResult.client_questions.map(
      (q, idx) => `${idx + 1}. [${q.priority.toUpperCase()} — ${q.topic}] ${q.question}`
    )
  ];
  copyText(lines.join("\n"), "Client questions copied to clipboard.");
}

/* -------------------------------------------------------------------------
 * Clipboard & Small DOM Helpers
 * ---------------------------------------------------------------------- */

async function copyText(text, successMessage) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
    } else {
      const temp = document.createElement("textarea");
      temp.value = text;
      temp.setAttribute("readonly", "");
      temp.style.position = "fixed";
      temp.style.left = "-9999px";
      document.body.appendChild(temp);
      temp.select();
      document.execCommand("copy");
      document.body.removeChild(temp);
    }
    showToast(successMessage);
  } catch {
    showToast("Could not copy automatically. Please select and copy the text manually.");
  }
}

function showToast(message) {
  el["toast"].textContent = message;
  el["toast"].classList.remove("hidden");
  if (state.toastTimer) clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => {
    el["toast"].classList.add("hidden");
  }, 2600);
}

function createBadge(text, modifierClass) {
  const span = document.createElement("span");
  span.className = `badge ${modifierClass}`;
  span.textContent = text;
  return span;
}

function createPriorityBadge(priority) {
  const level = String(priority || "medium").toLowerCase();
  const label = `${capitalize(level)} priority`;
  if (level === "high") return createBadge(label, "priority-high");
  if (level === "low") return createBadge(label, "priority-low");
  return createBadge(label, "priority-medium");
}

function createQuoteButton(quoteText, kind) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = `evidence-quote evidence-quote-${kind}`;
  btn.textContent = `“${quoteText}”`;
  btn.title = "Click to highlight this exact quote in the original request";
  btn.addEventListener("click", () => jumpToQuote(quoteText));
  return btn;
}

function createLabeledDetail(label, text) {
  const p = document.createElement("p");
  p.className = "finding-detail";
  const strong = document.createElement("strong");
  strong.textContent = label;
  p.append(strong, document.createTextNode(` ${String(text ?? "")}`));
  return p;
}

function createEmptyNote(text) {
  const div = document.createElement("div");
  div.className = "empty-column-note";
  div.textContent = text;
  return div;
}

function populateList(listEl, items) {
  clearElement(listEl);
  if (!Array.isArray(items) || items.length === 0) {
    listEl.classList.add("hidden");
    return;
  }
  items.forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    listEl.appendChild(li);
  });
  listEl.classList.remove("hidden");
}

function clearElement(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

function capitalize(value) {
  if (!value) return "";
  return value.charAt(0).toUpperCase() + value.slice(1);
}

function deepClone(obj) {
  return JSON.parse(JSON.stringify(obj));
}

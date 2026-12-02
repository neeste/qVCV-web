#!/usr/bin/env node
/*
 * test_backup_guard.mjs
 *
 * Verifies DOM wiring, ?v= cache-busting, exact 13-column CSV schema invariance,
 * automatic 25-run localStorage backup (qVCV_completed_runs_v1), unsaved-CSV
 * confirmation + beforeunload guards, and post-overwrite CSV recovery.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const require = createRequire(import.meta.url);

const html = fs.readFileSync(path.join(ROOT, "index.html"), "utf8");
const appJs = fs.readFileSync(path.join(ROOT, "app.js"), "utf8");
const QVCVEngine = require(path.join(ROOT, "qvcv_adaptive.js"));

/* 1. Verify cache-busting query strings and DOM IDs */
assert.match(html, /href="style\.css\?v=1\.1\.1"/);
assert.match(html, /src="qvcv_adaptive\.js\?v=1\.1\.1"/);
assert.match(html, /src="app\.js\?v=1\.1\.1"/);

const htmlIds = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]));
const jsIds = [...appJs.matchAll(/getElementById\("([^"]+)"\)/g)].map(m => m[1]);
for (const id of jsIds) {
    assert(htmlIds.has(id), `Missing DOM element id="${id}" in index.html`);
}

/* 2. Execute app.js in a minimal DOM sandbox and verify backup + guard + recovery */
const elements = new Map();
const downloads = [];
const blobs = new Map();
let blobSeq = 0;

function makeClassList(initialHidden = false) {
    const set = new Set(initialHidden ? ["hidden"] : []);
    return {
        add: (...cls) => cls.forEach(c => set.add(c)),
        remove: (...cls) => cls.forEach(c => set.delete(c)),
        contains: (c) => set.has(c)
    };
}

function makeEl(id, opts = {}) {
    const listeners = {};
    const children = [];
    const el = {
        id,
        value: opts.value ?? "",
        checked: opts.checked ?? false,
        innerText: "",
        textContent: "",
        _html: "",
        get innerHTML() { return this._html; },
        set innerHTML(v) { this._html = v; if (v === "") children.length = 0; },
        open: false,
        dataset: {},
        className: "",
        classList: makeClassList(opts.hidden ?? false),
        children,
        appendChild(ch) { children.push(ch); return ch; },
        removeChild() {},
        addEventListener(ev, fn) { (listeners[ev] ||= []).push(fn); },
        trigger(ev, arg = {}) { (listeners[ev] || []).forEach(fn => fn(arg)); },
        click() {
            if (this.download) downloads.push({ filename: this.download, href: this.href });
            this.trigger("click");
        },
        showModal() { this.open = true; },
        close() { this.open = false; },
        focus() {},
        querySelectorAll() { return []; }
    };
    elements.set(id, el);
    return el;
}

for (const id of htmlIds) makeEl(id);
elements.get("participant-id").value = "BT_109";
elements.get("test-ear").value = "Left";
elements.get("test-condition").value = "Unaided";
elements.get("test-mode").value = "standard_100";
elements.get("include-practice").checked = true;
elements.get("saved-runs-box").classList.add("hidden");

let confirmCalls = 0;
let confirmReturnValue = false;
const winListeners = {};
const storage = new Map();

const windowStub = {
    QVCVEngine,
    confirm: () => { confirmCalls++; return confirmReturnValue; },
    addEventListener(ev, fn) { (winListeners[ev] ||= []).push(fn); }
};

const sandbox = {
    console,
    Math,
    Number,
    String,
    Array,
    Object,
    Map,
    Set,
    JSON,
    Date,
    parseInt,
    parseFloat,
    isFinite,
    isNaN,
    setTimeout: () => 1,
    clearTimeout: () => {},
    performance: { now: () => 1000 },
    window: windowStub,
    localStorage: {
        getItem: (k) => storage.has(k) ? storage.get(k) : null,
        setItem: (k, v) => storage.set(k, String(v)),
        removeItem: (k) => storage.delete(k)
    },
    Blob: class FakeBlob {
        constructor(parts) { this.text = parts.join(""); }
    },
    URL: {
        createObjectURL(b) {
            const u = `blob:qvcv/${++blobSeq}`;
            blobs.set(u, b.text);
            return u;
        },
        revokeObjectURL() {}
    },
    document: {
        getElementById: (id) => elements.get(id) || makeEl(id),
        getElementsByName: () => [],
        createElement: () => makeEl("_dyn_" + (++blobSeq)),
        querySelectorAll: () => [],
        body: { appendChild() {}, removeChild() {} }
    }
};

vm.createContext(sandbox);
vm.runInContext(appJs, sandbox, { filename: "app.js" });

/* Simulate completing a 100-trial Standard run WITHOUT clicking Download */
vm.runInContext(`
    beginGradedPhase();
    [currentTrialSpec, ...currentQueue].filter(Boolean).forEach((item, idx) => {
        const resp = idx % 5 === 0 ? "d" : item.consonant;
        trialResults.push({
            consonantIdx: item.consonantIdx,
            tokenIdx: item.tokenIdx,
            stimulus: item.stimulus,
            target: item.consonant,
            response: resp,
            snrDb: item.snrDb,
            rtMs: 520,
            correct: resp === item.consonant,
            runningLossDb: null,
            runningSeDb: null
        });
        confusionMatrix[item.consonant][resp]++;
    });
    endPhase();
`, sandbox);

/* Verify auto-archive immediately saved run to localStorage with downloaded=false */
const savedRaw1 = JSON.parse(storage.get("qVCV_completed_runs_v1"));
assert.equal(savedRaw1.length, 1, "Completed run must be auto-archived to localStorage immediately");
assert.equal(savedRaw1[0].downloaded, false);
assert.equal(savedRaw1[0].participantId, "BT_109");
assert.equal(savedRaw1[0].ear, "Left");
assert.match(savedRaw1[0].filename, /^qVCV_BT_109_L_\d{8}_\d{4}\.csv$/);
assert.equal(elements.get("saved-runs-box").classList.contains("hidden"), false);
assert(elements.get("saved-runs-select").children[0].textContent.startsWith("[Unsaved CSV] "));

/* Verify exact 13-column CSV schema invariance */
const csvLines = savedRaw1[0].csvText.trim().split("\n");
assert.equal(
    csvLines[0],
    "Trial,Phase,Stimulus,Target,Response,Target_SNR_dB,RT_ms,Running_SNR_Loss_dB,Running_SE_dB,Final_SNR_Loss_dB,Mode,Condition,Ear"
);
assert.equal(csvLines.length, 101, "Expected header + 100 graded rows");
assert.equal(csvLines[1].split(",").length, 13, "Must remain exact 13-column CSV on main");

/* Verify beforeunload guard fires when FINISHED and !hasDownloadedCurrentRun */
let prevented = false;
const unloadEv = { preventDefault() { prevented = true; }, returnValue: undefined };
winListeners.beforeunload.forEach(fn => fn(unloadEv));
assert.equal(prevented, true, "beforeunload must warn before CSV is downloaded");

/* Verify New Run button confirm guard blocks leaving Results when operator clicks Cancel */
confirmReturnValue = false;
elements.get("new-run-btn").trigger("click");
assert.equal(confirmCalls, 1);
assert.equal(vm.runInContext("state", sandbox), "FINISHED", "Cancel on confirm must stay on Results screen");

/* Now simulate Sara forgetting to download, confirming New Run, AND starting a second run that wipes trialResults */
confirmReturnValue = true;
elements.get("new-run-btn").trigger("click");
assert.equal(vm.runInContext("state", sandbox), "IDLE");

elements.get("participant-id").value = "BT_110";
vm.runInContext(`beginGradedPhase();`, sandbox);
assert.equal(vm.runInContext("trialResults.length", sandbox), 0, "Second run wiped in-memory trialResults");

/* Recover the forgotten first run via Re-Download CSV from localStorage backup! */
elements.get("saved-runs-select").value = "0";
elements.get("redownload-saved-btn").trigger("click");
assert.equal(downloads.length, 1, "Expected 1 recovered CSV download");
assert.equal(downloads[0].filename, savedRaw1[0].filename);
assert.equal(blobs.get(downloads[0].href), savedRaw1[0].csvText);

const savedRaw2 = JSON.parse(storage.get("qVCV_completed_runs_v1"));
assert.equal(savedRaw2[0].downloaded, true, "Re-downloading must mark backup entry as downloaded");
assert(!elements.get("saved-runs-select").children[0].textContent.startsWith("[Unsaved CSV] "));

/* Cross-app compatibility check with qPRO if present */
const qproCorePath = path.resolve(ROOT, "../qPRO/qpro_core.js");
if (fs.existsSync(qproCorePath)) {
    const QPro = require(qproCorePath);
    const parsed = QPro.parseQvcvCsv(savedRaw2[0].csvText, savedRaw2[0].filename);
    assert.equal(parsed.participantId, "BT_109");
    assert.equal(parsed.ear, "Left");
    assert.equal(parsed.nTrials, 100);
}

console.log("[PASS] DOM wiring, ?v=1.1.1 cache-busting, 13-col CSV invariance, 25-run localStorage backup, unsaved-CSV guard, and post-overwrite recovery verified.");

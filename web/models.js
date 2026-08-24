import { app } from "../../scripts/app.js";

const NODE_ID = "OpenAIAPINode";

function isTarget(node) {
    return node && (node.comfyClass === NODE_ID || node.type === NODE_ID);
}

function getStreamWidget(node) {
    return (node.widgets || []).find((w) => w.name === "stream_display");
}

// Live stream updates from the server; unknown WS types are only dispatched
// to registered listeners, so the handler must be added at startup.
const api = window.comfyAPI && window.comfyAPI.api && window.comfyAPI.api.api;
if (api && typeof api.addEventListener === "function") {
    api.addEventListener("openai_api_stream", (e) => {
        const d = (e && e.detail) || {};
        const graph = app.graph;
        if (!graph || !graph.getNodeById) return;
        const node = graph.getNodeById(d.node);
        if (!node || !isTarget(node)) return;
        const w = getStreamWidget(node);
        if (!w) return;
        const el = w.element;
        // Check before the content grows, follow the stream unless the
        // user scrolled up to read.
        const atBottom = el ? el.scrollHeight - el.scrollTop - el.clientHeight < 30 : false;
        w.value = d.text || "";
        if (el && atBottom) {
            el.scrollTop = el.scrollHeight;
        }
        graph.setDirtyCanvas(true);
    });
    api.addEventListener("executing", (e) => {
        const d = (e && e.detail) || {};
        const graph = app.graph;
        if (!graph || !graph.getNodeById) return;
        const node = graph.getNodeById(d.node);
        if (!node || !isTarget(node)) return;
        const w = getStreamWidget(node);
        if (w && w.value) {
            w.value = "";
            graph.setDirtyCanvas(true);
        }
    });
}

function toTextWidget(node, mw) {
    const ws = node.widgets || [];
    if (!mw || mw.type !== "combo") return;
    const current = mw.value;
    const index = ws.indexOf(mw);
    node.removeWidget(mw);
    const textW = node.addWidget("text", "model", current, null, {});
    ws.splice(index, 0, textW);
    ws.splice(ws.lastIndexOf(textW), 1);
    if (node.graph && node.graph.setDirtyCanvas) node.graph.setDirtyCanvas(true);
}

function loadModels(node) {
    const widgets = node.widgets;
    if (!widgets) return;
    if (!widgets.find((w) => w.name === "model")) return;

    // Debounced: nodeCreated and afterConfigureGraph fire back to back, and
    // saved widget values may land after both, so read fresh values at fire
    // time. If the key is not there yet, retry a few times.
    if (node._openaiModelsTimer) clearTimeout(node._openaiModelsTimer);
    const attempt = () => {
        node._openaiModelsTimer = null;
        if (!node.graph) return;
        // Saved values land after nodeCreated, so re-sync the button label
        // here (it also retries until the key value arrives).
        if (node._openaiRefreshKeyLabel) node._openaiRefreshKeyLabel();
        const ws = node.widgets || [];
        const mw = ws.find((w) => w.name === "model");
        if (!mw) return;
        const bw = ws.find((w) => w.name === "base_url");
        const baseNow = bw ? String(bw.value || "").trim() : "";
        if (!baseNow) return;
        const keyW = ws.find((w) => w.name === "api_key");
        const key = keyW ? keyW.value : "";
        if (!key) {
            if ((node._openaiModelsRetries = (node._openaiModelsRetries || 0) + 1) <= 10) {
                node._openaiModelsTimer = setTimeout(attempt, 300);
            }
            return;
        }
        node._openaiModelsRetries = 0;
        // Fetched via the local ComfyUI route (same origin): the new frontend
        // CSP blocks direct browser fetch to external LLM servers.
        fetch("/openai_api/models", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ base_url: baseNow, api_key: key }),
        })
            .then((r) => (r.ok ? r.json() : null))
            .then((data) => {
                if (!node.graph) return;
                const wsNow = node.widgets || [];
                const mwNow = wsNow.find((w) => w.name === "model");
                if (!mwNow) return;
                const models = [];
                for (const m of (data && data.data) || []) {
                    models.push(m.id);
                    for (const a of m.aliases || []) {
                        if (!models.includes(a)) models.push(a);
                    }
                }
                if (!models.length) {
                    // bad url/api_key or empty list: fall back to a plain
                    // text field so the model name can be typed by hand
                    if (mwNow.type === "combo") toTextWidget(node, mwNow);
                    return;
                }
                const current = mwNow.value;
                const initial = models.includes(current) ? current : models[0];
                if (mwNow.type === "combo") {
                    // base_url/api_key changed: refresh the existing dropdown
                    mwNow.options.values = models;
                    mwNow.value = initial;
                    if (node.graph.setDirtyCanvas) node.graph.setDirtyCanvas(true);
                    return;
                }
                const index = wsNow.indexOf(mwNow);
                node.removeWidget(mwNow);
                const combo = node.addWidget("combo", "model", initial, null, {
                    values: models,
                });
                wsNow.splice(index, 0, combo);
                wsNow.splice(wsNow.lastIndexOf(combo), 1);
            })
            .catch(() => {
                if (!node.graph) return;
                const mwNow = (node.widgets || []).find((w) => w.name === "model");
                if (mwNow && mwNow.type === "combo") toTextWidget(node, mwNow);
            });
    };
    node._openaiModelsTimer = setTimeout(attempt, 150);
}

function hook(widget, node) {
    if (!widget || widget._openaiModelsHooked) return;
    widget._openaiModelsHooked = true;
    const prevCallback = widget.callback;
    widget.callback = function (v) {
        if (prevCallback) prevCallback.call(this, v);
        loadModels(node);
    };
}

function relayout(node) {
    // arrange() throws NullGraphError while configure is creating the node
    // (nodeCreated fires before the node joins the graph)
    if (node.graph && typeof node.arrange === "function") {
        node.arrange();
    }
    if (typeof node.expandToFitContent === "function") {
        node.expandToFitContent();
    }
    if (node.graph && typeof node.graph.setDirtyCanvas === "function") {
        node.graph.setDirtyCanvas(true, true);
    }
}

const BBOX_FIELDS = ["bbox_type", "bbox_field", "bbox_rebase"];

function applyBboxVisibility(node, grow) {
    const ws = node.widgets || [];
    const eb = ws.find((w) => w.name === "extract_bbox");
    if (!eb) return;
    const show = !!eb.value;
    for (const name of BBOX_FIELDS) {
        const w = ws.find((x) => x.name === name);
        if (w) w.hidden = !show;
    }
    // Keep the node height in sync with the visible widgets: grow when the
    // fields appear, shrink when they go.
    const cs = node.computeSize ? node.computeSize() : null;
    if (cs) {
        const h = grow ? Math.max(node.size[1], cs[1]) : Math.min(node.size[1], cs[1]);
        node.setSize([node.size[0], h]);
    }
    relayout(node);
}

function showKeyDialog(node, keyW, refreshLabel) {
    if (node._openaiKeyDialog) {
        node._openaiKeyDialog.focus();
        return;
    }
    const input = document.createElement("input");
    input.type = "password";
    input.placeholder = "API key (empty to clear)";
    input.style.width = "280px";
    const okBtn = document.createElement("button");
    okBtn.type = "button";
    okBtn.textContent = "OK";
    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.textContent = "Cancel";
    let dlg;
    const done = (save) => {
        node._openaiKeyDialog = null;
        if (dlg) {
            dlg.close();
            dlg.element.remove();
        }
        if (save) {
            keyW.value = input.value.trim();
            refreshLabel();
            if (node.graph && node.graph.setDirtyCanvas) node.graph.setDirtyCanvas(true, true);
            loadModels(node);
        }
    };
    okBtn.onclick = () => done(true);
    cancelBtn.onclick = () => done(false);
    input.onkeydown = (e) => {
        if (e.key === "Enter") done(true);
        else if (e.key === "Escape") done(false);
    };
    const CD = window.comfyAPI && window.comfyAPI.dialog && window.comfyAPI.dialog.ComfyDialog;
    if (!CD) {
        // fallback in case the core dialog goes away in an update
        const v = window.prompt("API key (empty to clear)");
        if (v !== null) {
            keyW.value = v.trim();
            refreshLabel();
            if (node.graph && node.graph.setDirtyCanvas) node.graph.setDirtyCanvas(true, true);
            loadModels(node);
        }
        return;
    }
    dlg = new CD("div", [okBtn, cancelBtn]);
    dlg.show(input);
    node._openaiKeyDialog = input;
    setTimeout(() => input.focus(), 0);
}

function setupApiKeyButton(node, keyW) {
    if (!keyW || (node.widgets || []).find((w) => w.name === "api_key_button")) return;
    // The key lives in the (hidden) api_key widget and is never displayed;
    // the visible row is a button that opens a dialog to set it.
    keyW.hidden = true;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "comfy-multiline-input";
    // NB: keep this widget SERIALIZABLE (no widget.serialize = false): the
    // core serializer writes widgets_values by array index, so a skipped
    // widget leaves a hole and shifts every value after it on restore.
    // The button value is always "" and is harmless in the saved data.
    const w = node.addDOMWidget("api_key_button", "button", btn, {
        hideOnZoom: false,
        getMinHeight: () => 44,
        getMaxHeight: () => 44,
    });
    const idx = node.widgets.indexOf(keyW);
    node.widgets.splice(node.widgets.indexOf(w), 1);
    node.widgets.splice(idx + 1, 0, w);
    const refreshLabel = () => {
        btn.textContent = keyW.value ? "api_key (set)" : "api_key (empty)";
    };
    node._openaiRefreshKeyLabel = refreshLabel;
    btn.onclick = () => showKeyDialog(node, keyW, refreshLabel);
    refreshLabel();
}

function setupNode(node) {
    if (node._openaiNodeSetup) return;
    const widgets = node.widgets;
    if (!widgets) return;
    node._openaiNodeSetup = true;
    const keyW = widgets.find((w) => w.name === "api_key");
    setupApiKeyButton(node, keyW);
    // Keep the live stream field compact (4 lines, scrollable). The DOM
    // widget row height comes from options.getMinHeight (row = height -
    // 2*margin), so pin 72 -> a 52px box the h-full textarea fits into.
    const streamW = widgets.find((w) => w.name === "stream_display");
    if (streamW) {
        streamW.options.getMinHeight = () => 72;
        streamW.options.getMaxHeight = () => 72;
        if (streamW.element) streamW.element.rows = 4;
    }
    // extra_params: compact 2-line box
    const extraW = widgets.find((w) => w.name === "extra_params");
    if (extraW) {
        extraW.options.getMinHeight = () => 46;
        extraW.options.getMaxHeight = () => 46;
        if (extraW.element) extraW.element.rows = 2;
    }
    // bbox_* fields follow the extract_bbox toggle; hide them by default.
    const bboxToggle = widgets.find((w) => w.name === "extract_bbox");
    if (bboxToggle && !bboxToggle._openaiBboxHooked) {
        bboxToggle._openaiBboxHooked = true;
        const prevCallback = bboxToggle.callback;
        bboxToggle.callback = function (v) {
            if (prevCallback) prevCallback.call(this, v);
            applyBboxVisibility(node, !!v);
        };
    }
    // Prime the core "control before generate" once-flag: it skips the
    // first queue after a page load, which would leave the seed unchanged
    // on the user's first run.
    for (const w of widgets) {
        if (/^control_(before|after)_generate$/.test(w.name) && typeof w.beforeQueued === "function") {
            w.beforeQueued({ isPartialExecution: false });
        }
    }
    applyBboxVisibility(node, false);
    relayout(node);
    // DOM widget row heights settle after the Vue layout pass, so the
    // computeSize above can be stale for nodes saved with more fields
    // visible. One-shot shrink fit once the layout has settled.
    setTimeout(() => {
        if (!node.graph) return;
        const cs = node.computeSize ? node.computeSize() : null;
        if (cs && node.size[1] > cs[1] + 4) {
            node.setSize([node.size[0], cs[1]]);
            relayout(node);
        }
    }, 400);
    hook(widgets.find((w) => w.name === "base_url"), node);
    hook(keyW, node);
    loadModels(node);
}

app.registerExtension({
    name: "OpenAIAPINode.Models",
    async nodeCreated(node) {
        if (!isTarget(node)) return;
        setupNode(node);
    },
    async afterConfigureGraph() {
        const graph = app.graph;
        if (!graph || !graph._nodes) return;
        for (const node of graph._nodes) {
            if (isTarget(node)) {
                setupNode(node);
                // Saved widget values may land after nodeCreated; the
                // debounced loadModels re-reads them at fire time.
                loadModels(node);
            }
        }
    },
});


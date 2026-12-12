"""Reviewer-facing pages. Study data are supplied only by the gated local server."""

from html import escape

from src.hard_examples import CATEGORIES, DIGIT_VALUES

DEFINITIONS = {
    "genuinely_ambiguous": "Multiple interpretations are plausible and the image supports no clear choice.",
    "unusual_but_readable": "The handwriting is atypical and the original label is reasonably interpretable.",
    "probably_mislabeled": "The image appears to represent a different digit with sufficient visual confidence.",
    "uncertain": "There is insufficient evidence for the other categories. Use this for ordinary readable images and explain why.",
}

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f4;color:#172c29;font:16px/1.5 system-ui,sans-serif}
main{max-width:980px;margin:auto;padding:28px 18px 56px}h1{font-size:clamp(1.7rem,5vw,2.4rem);margin:.1em 0}
p{margin:.5em 0 1em}.top{margin-bottom:20px}.card{background:white;border:1px solid #d5e0dc;border-radius:16px;padding:20px}
.columns{display:grid;grid-template-columns: minmax(230px,1fr) minmax(280px,1.3fr);gap:18px}
@media(max-width:620px){.columns{grid-template-columns:1fr}}
.digit{display:block;width:224px;height:224px;max-width:100%;object-fit:contain;image-rendering:pixelated;background:black;margin:12px auto}
label{display:block;font-weight:600;margin:.55em 0}label small{display:block;font-weight:400}
select,textarea,button{font:inherit}select,textarea{width:100%;padding:8px;border:1px solid #718a81;border-radius:7px;background:white;color:inherit}
textarea{min-height:70px}button{background:#145a50;color:white;border:0;border-radius:8px;padding:8px 13px;cursor:pointer}
button:disabled{opacity:.5;cursor:default}a{color:#145a50}.actions{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:12px}
#progress{font-variant-numeric:tabular-nums}#message{min-height:1.6em;font-weight:600}pre{white-space:pre-wrap}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(112px,1fr));gap:12px}
.grid figure{margin:0;background:white;padding:8px;text-align:center}.grid img{width:84px;height:84px;image-rendering:pixelated}
.grid figcaption{font-size:11px;overflow-wrap:anywhere}
:focus-visible{outline:3px solid #ba6200;outline-offset:3px}
"""


def options(values):
    return "".join(f'<option value="{escape(value)}">{escape(value.replace("_", " "))}</option>' for value in values)


def review_page(stage):
    is_a = stage == "a"
    if is_a:
        fields = f"""
<label>Your interpretation<select name="interpretation" required><option value="">Choose</option>{options((*DIGIT_VALUES, 'undecidable'))}</select></label>
<label>Alternative digit (optional)<select name="alternative"><option value="">None</option>{options(DIGIT_VALUES)}</select></label>
<label>Confidence<select name="confidence" required><option value="">Choose</option>{options(('low', 'medium', 'high'))}</select></label>
<label>Unusual handwriting?<select name="unusual" required><option value="">Choose</option>{options(('yes', 'no', 'unsure'))}</select></label>"""
        final = f"""
<label>Prior exposure to prediction-labeled examples from this project?
<select id="exposure"><option value="">Choose</option>{options(('yes','no','unsure'))}</select></label>
<button id="finish" type="button">Lock Stage A</button>
<a id="next-stage" href="/stage-b" hidden>Open Stage B</a>"""
        intro = "Record what you see in each image. Save all responses before locking this stage."
        extra = ""
    else:
        fields = '<label>Final category<select name="category" required><option value="">Choose</option>' + options(CATEGORIES) + "</select></label>"
        fields += "<details><summary>Category definitions</summary><dl>" + "".join(
            f"<dt>{escape(key)}</dt><dd>{escape(value)}</dd>" for key, value in DEFINITIONS.items()
        ) + "</dl></details>"
        final = """<button id="finish" type="button">Finalize Stage B</button>
<a id="download" href="/export" hidden>Download completed annotations</a>"""
        intro = "Consider the recorded digit alongside your locked interpretation. A disagreement alone does not establish a label error."
        extra = '<p id="recorded"></p><details><summary>Your locked Stage A response</summary><pre id="locked"></pre></details>'
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MNIST review | Stage {stage.upper()}</title><style>{STYLE}</style>
<main data-stage="{stage}"><header class="top"><h1>MNIST review | Stage {stage.upper()}</h1>
<p>{intro}</p><p id="progress" aria-live="polite"></p><a href="/gallery" target="_blank" rel="noopener">Open blind gallery</a></header>
<div class="columns"><section class="card" aria-label="Review image">
<p id="review-id"></p><img id="image" class="digit" alt="Handwritten digit under review">{extra}
<div class="actions"><button id="prev" type="button">Previous</button><button id="next" type="button">Next</button>
<button id="missing" type="button">Go to next unanswered</button></div></section>
<section class="card"><form id="response">{fields}
<label>Reviewer notes<textarea name="notes" maxlength="2000" rows="3"></textarea></label>
<button id="save" type="submit">Save response</button></form>
<p id="message" aria-live="polite"></p><hr>{final}</section></div></main>
<script>{SCRIPT.replace("/* show original */", "" if is_a else STAGE_B_DISPLAY)}</script></html>"""
    return page


STAGE_B_DISPLAY = r"""
  if (stage === "b") {
    el("recorded").textContent = "Recorded MNIST digit: " + item.original_label;
    el("locked").textContent = Object.entries(item.stage_a)
      .map(([key, value]) => key + ": " + value).join("\n");
  }
"""

SCRIPT = r"""
const stage = document.querySelector("main").dataset.stage;
const el = id => document.getElementById(id);
const form = el("response");
let status, index = 0, dirty = false, busy = false;
function message(text) { el("message").textContent = text; }
async function api(url, data) {
  const options = data === undefined ? {} : {method:"POST",
    headers:{"Content-Type":"application/json","X-Review-Request":"1"}, body:JSON.stringify(data)};
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}
async function refresh() {
  status = await api("/api/status");
  const done = status.saved[stage].length;
  el("progress").textContent = done + " of " + status.ids.length + " saved";
  const locked = stage === "a" ? status.locked : status.finalized;
  for (const control of form.elements) control.disabled = locked;
  el("finish").disabled = locked || done !== status.ids.length;
  if (stage === "a") {
    el("next-stage").hidden = !status.locked;
    el("exposure").disabled = locked;
    if (locked) el("exposure").value = status.prior_exposure;
  } else el("download").hidden = !status.finalized;
}
async function show() {
  const id = status.ids[index];
  const item = await api("/api/" + stage + "/" + id);
  el("review-id").textContent = id + "  |  " + (index + 1) + " of " + status.ids.length;
  el("image").src = "/image/" + id + ".png";
  for (const input of form.elements) {
    if (input.name) input.value = (item.response && item.response[input.name]) || "";
  }
  /* show original */
  el("prev").disabled = index === 0;
  el("next").disabled = index === status.ids.length - 1;
  el("missing").disabled = status.saved[stage].length === status.ids.length;
  dirty = false;
}
function nextMissing() {
  for (let offset = 1; offset <= status.ids.length; offset++) {
    const n = (index + offset) % status.ids.length;
    if (!status.saved[stage].includes(status.ids[n])) return n;
  }
  return index;
}
async function go(n) {
  if (dirty && !confirm("Leave without saving this response?")) return;
  index = n;
  await show();
  message("");
}
async function action(work) {
  if (busy) return;
  busy = true;
  try { await work(); } catch (error) { message(error.message); }
  finally { busy = false; }
}
form.oninput = () => { dirty = true; };
window.addEventListener("beforeunload", event => {
  if (dirty) { event.preventDefault(); event.returnValue = ""; }
});
form.onsubmit = event => {
  event.preventDefault();
  action(async () => {
    await api("/api/" + stage + "/" + status.ids[index], Object.fromEntries(new FormData(form)));
    dirty = false;
    await refresh();
    message("Response saved.");
    el("missing").disabled = status.saved[stage].length === status.ids.length;
  });
};
el("prev").onclick = () => action(() => go(index - 1));
el("next").onclick = () => action(() => go(index + 1));
el("missing").onclick = () => action(() => go(nextMissing()));
el("finish").onclick = () => action(async () => {
  if (dirty) throw new Error("Save or discard the current edits first.");
  const exposure = stage === "a" ? el("exposure").value : null;
  if (stage === "a" && !exposure) throw new Error("Choose a prior exposure response.");
  if (!confirm(stage === "a" ? "Lock every Stage A response and enable Stage B?"
                             : "Finalize all responses and enable the export?")) return;
  await api("/api/finish/" + stage, stage === "a" ? {prior_exposure:exposure} : {});
  await refresh();
  message(stage === "a" ? "Stage A locked. You can now open Stage B." : "Review finalized. Download your export.");
});
action(async () => {
  await refresh();
  index = status.ids.findIndex(id => !status.saved[stage].includes(id));
  if (index < 0) index = 0;
  await show();
});
"""


def gallery_page(ids):
    cards = "".join(f'<figure><img loading="lazy" src="/image/{escape(key)}.png" alt="Review image">'
                    f'<figcaption>{escape(key)}</figcaption></figure>' for key in ids)
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Blind gallery</title>'
            f'<style>{STYLE}</style><main><h1>Blind gallery</h1><div class="grid">{cards}</div></main></html>')

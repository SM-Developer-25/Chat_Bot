"use strict";

const directory = "https://www.tn.gov.in/con_cmsc.php?back_type=cd_back&id=28";
const badOutput = /<\s*\/?\s*(?:antml[_:]|tool_call\b|function_call\b)|(?:svg\s*){4,}/i;

function isTamilNaduCM(question) {
  const q = question.toLowerCase().replace(/[?.!,]/g, "").replace(/\s+/g," ").trim();
  return /^(?:(?:hi|hey|hello) )?(?:(?:who is|whos|tell me|what is) )?(?:the )?(?:current |present )?(?:(?:tamil ?nadu|tn) (?:chief minister|cm)|(?:chief minister|cm) (?:of |in )?(?:tamil ?nadu|tn))(?: name)?(?: now| today)?$/.test(q);
}

async function directoryAnswer(fetchFn, stripHtml) {
  try {
    const r = await fetchFn(directory, {signal: AbortSignal.timeout(4000), redirect:"error", cache:"no-store"});
    if (!r.ok) return null;
    const html = await r.text();
    for (const row of html.match(/<tr\b[^>]*>[\s\S]*?<\/tr>/gi) || []) {
      const cells = [...row.matchAll(/<t[dh]\b[^>]*>([\s\S]*?)<\/t[dh]>/gi)]
        .map(m => stripHtml(m[1]).replace(/\s+/g," ").trim());
      const i = cells.findIndex(c => /^(?:hon(?:ou?rable|['’]?ble)\s+)?chief minister$/i.test(c));
      const name = cells[i+1];
      if (i >= 0 && name && /^(?:Thiru|Tmt|Selvi|Dr|Shri)\.? [a-zA-Z. '’-]{3,70}$/.test(name)) {
        return 'The Chief Minister of Tamil Nadu is **'+name+'**.\n\n[Source: Government of Tamil Nadu]('+directory+')';
      }
    }
  } catch { /* Use the regular live search if the directory is unavailable. */ }
  return null;
}

// Hold potential markup across chunk boundaries. The final message is validated separately.
function protectStream(opts) {
  if (!opts.onDelta) return opts;
  let held = false, tail = "";
  return {...opts, onReset() {
    held = false;
    tail = "";
    opts.onReset?.();
  }, onDelta(chunk) {
    if (held) return;
    const value = tail + chunk;
    if (value.includes("<") || badOutput.test(value)) { held = true; return; }
    tail = value.slice(-32);
    opts.onDelta(chunk);
  }};
}
module.exports = {isTamilNaduCM, directoryAnswer, badOutput, protectStream};

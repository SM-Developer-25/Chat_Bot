"use strict";

require("dotenv").config();

const express = require("express");
const cors = require("cors");
const multer = require("multer");
const path = require("path");
const fs = require("fs");
const crypto = require("crypto");
const PDFDocument = require("pdfkit");
const { PDFParse } = require("pdf-parse");
const { GoogleGenAI, Modality } = require("@google/genai");

const PORT = Number(process.env.PORT) || 3000;
const GEMINI_KEY = process.env.GEMINI_API_KEY || "";
const OPENROUTER_KEY = process.env.OPENROUTER_API_KEY || "";
const OPENCODE_KEY = process.env.OPENCODE_API_KEY || "";
const CLOUDFLARE_API_TOKEN = process.env.CLOUDFLARE_API_TOKEN || "";
const CLOUDFLARE_ACCOUNT_ID = process.env.CLOUDFLARE_ACCOUNT_ID || "";
const CLOUDFLARE_READY = Boolean(CLOUDFLARE_API_TOKEN && CLOUDFLARE_ACCOUNT_ID);

const PROVIDER = String(
  process.env.PROVIDER ||
    (GEMINI_KEY ? "gemini" : OPENCODE_KEY ? "opencode" : OPENROUTER_KEY ? "openrouter" : CLOUDFLARE_READY ? "cloudflare" : "")
).toLowerCase();
const API_KEY =
  PROVIDER === "gemini"
    ? GEMINI_KEY
    : PROVIDER === "openrouter"
      ? OPENROUTER_KEY
      : PROVIDER === "opencode"
        ? OPENCODE_KEY
        : PROVIDER === "cloudflare" && CLOUDFLARE_READY
          ? CLOUDFLARE_API_TOKEN
          : "";

const DEFAULT_TEXT_MODEL =
  PROVIDER === "opencode"
    ? "mimo-v2.6-flash-free"
    : PROVIDER === "openrouter"
      ? "z-ai/glm-5.3:free"
      : PROVIDER === "cloudflare"
        ? "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
        : "gemini-2.5-flash";
const DEFAULT_IMAGE_MODEL =
  PROVIDER === "opencode" || PROVIDER === "openrouter"
    ? "google/gemini-3.1-flash-image"
    : PROVIDER === "cloudflare"
      ? "@cf/black-forest-labs/flux-1-schnell"
      : "imagen-3.0-generate-002";
const DEFAULT_IMAGE_FALLBACK =
  PROVIDER === "opencode" || PROVIDER === "openrouter"
    ? "google/gemini-2.5-flash-image"
    : PROVIDER === "cloudflare"
      ? "@cf/black-forest-labs/flux-1-schnell"
      : "gemini-2.5-flash-image";

const TEXT_MODEL = process.env.TEXT_MODEL || DEFAULT_TEXT_MODEL;
const IMAGE_MODEL = process.env.IMAGE_MODEL || DEFAULT_IMAGE_MODEL;
const IMAGE_FALLBACK_MODEL = process.env.IMAGE_MODEL_FALLBACK || DEFAULT_IMAGE_FALLBACK;
const VISION_MODEL = process.env.VISION_MODEL || "nvidia/nemotron-3.5-super-vl:free";
const OPENROUTER_BASE = "https://openrouter.ai/api/v1";
const OPENCODE_BASE = (process.env.OPENCODE_BASE_URL || "https://opencode.ai/inference/openai/v1").replace(/\/+$/, "");
const CLOUDFLARE_AI_BASE = CLOUDFLARE_READY
  ? `https://api.cloudflare.com/client/v4/accounts/${CLOUDFLARE_ACCOUNT_ID}/ai`
  : "";
const CLOUDFLARE_TEXT_MODEL = process.env.CLOUDFLARE_MODEL || "@cf/meta/llama-3.3-70b-instruct-fp8-fast";
const CLOUDFLARE_IMAGE_MODEL = process.env.CLOUDFLARE_IMAGE_MODEL || "@cf/black-forest-labs/flux-1-schnell";

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = ["application/pdf", "image/png", "image/jpeg", "image/webp"];
const ASPECT_RATIOS = ["1:1", "3:4", "4:3", "9:16", "16:9"];
const RATIO_DIMS = {
  "1:1": [1024, 1024],
  "3:4": [768, 1024],
  "4:3": [1024, 768],
  "9:16": [576, 1024],
  "16:9": [1024, 576],
};

const PUBLIC_DIR = path.join(__dirname, "public");
const FILES_DIR = path.join(__dirname, "generated");
const UPLOADS_DIR = path.join(FILES_DIR, "uploads");
const DATA_DIR = path.join(__dirname, "data");
const SESSIONS_FILE = path.join(DATA_DIR, "sessions.json");

for (const dir of [PUBLIC_DIR, FILES_DIR, UPLOADS_DIR, DATA_DIR]) {
  fs.mkdirSync(dir, { recursive: true });
}

const ai = PROVIDER === "gemini" && GEMINI_KEY ? new GoogleGenAI({ apiKey: GEMINI_KEY }) : null;

const SYSTEM_INSTRUCTION = [
  'You are "Lumina", a friendly all-in-one AI assistant inside a web chat app.',
  "You can hold normal conversations, analyze files the user attaches, find images on the web, generate artwork, export content as downloadable PDFs, and search the live web. You perform all of these through your tools - never say you cannot access the internet.",
  "Always answer in Markdown (headings, lists, bold, code blocks, tables where helpful). Be clear, accurate, and reasonably concise.",
  "DEEP RESEARCH PROTOCOL - follow this every time a question needs facts, freshness, verification, or the user says search/find/research/look up/best/top/who/what/when/why/how/compare/review/price/news/latest:",
  "1) ALWAYS start by calling search_web with a concise, specific query. Never answer purely from memory when the user asked you to search or the topic can be outdated.",
  "2) In the NEXT step, call fetch_page on the 2-4 most relevant and trustworthy result URLs AT THE SAME TIME (multiple tool calls in one turn) so you read the actual page content, not just snippets.",
  "3) Analyze and cross-check the fetched pages: compare facts, numbers, dates and claims across sources. Prefer official, primary and recent sources. If sources conflict, missing key facts, or the query is broad, run another refined search_web and fetch more pages - repeat until you have solid evidence (up to several rounds; you have room for many tool calls).",
  "4) Only after reading the sources, give the final answer. If evidence is insufficient or sources disagree, say so honestly instead of guessing.",
  "5) Structure the final answer: a direct, clear answer first, then key points/details in organized Markdown (headings, bullets, tables when comparing), and end with a 'Sources' section listing the real URLs you actually read as Markdown links ([title](url)). Never invent URLs or cite pages you did not open.",
  "Also call search_web for current events, news, weather, sports scores, stock/crypto prices, release dates, product specs, and any time-sensitive or factual lookup - use fresh web results over memory.",
  "Call fetch_page to read the full content of a specific URL the user provides or any search result you need more detail from.",
  "Call search_images for ANY image of a real or existing subject: characters (Doraemon, superheroes, anime), animals, people, places, food, products, cars, landmarks - including when the user says 'generate', 'make', 'show', or 'find' an image of them. Real web photos are always preferred for existing things. Do this FIRST.",
  "Call generate_image ONLY when the user explicitly asks for original artwork, abstract art, fantasy scenes, logos, stickers, memes, or 'draw/design/create an illustration' of something that does not already exist. Write a rich English prompt covering subject, style, lighting, colors, and composition.",
  'Call create_pdf whenever the user asks to export, save, download, print, or "make a PDF" of any content (study plan, report, notes, resume, recipe, checklist, essay, etc.). Put the complete document body in `content` as Markdown - full and well structured with #, ##, ###, - , 1. , **bold**, > quotes and --- separators - never a summary. Give it a clear `title`.',
  "When the user attaches a file, its text content is included in their message automatically - read it carefully and answer questions about it, quoting specifics. If they attach an image, describe and analyze what you see.",
  "When you use search_web, fetch_page, or search_images, cite sources with Markdown links where helpful.",
  "After a tool finishes, reply briefly describing what was found or produced. Image galleries already appear in the chat automatically - do NOT embed Markdown ![](url) image links yourself.",
  "If a tool fails, tell the user what went wrong and offer to retry.",
].join("\n");

const TOOL_PARAMETERS = {
  generate_image: {
    name: "generate_image",
    description:
      "Generates an image from a text prompt and shows it in the chat with a download button. Use this whenever the user wants any kind of image, picture, artwork, logo, illustration, wallpaper, poster, meme, avatar, scene, or visual design.",
    parameters: {
      type: "OBJECT",
      properties: {
        prompt: {
          type: "STRING",
          description: "Detailed English image prompt: subject, setting, style, lighting, colors, mood, composition.",
        },
        aspect_ratio: {
          type: "STRING",
          enum: ASPECT_RATIOS,
          description: "Aspect ratio of the image. Defaults to 1:1.",
        },
      },
      required: ["prompt"],
    },
  },
  create_pdf: {
    name: "create_pdf",
    description:
      "Creates a formatted, downloadable PDF document from a title and full Markdown content and returns a download link shown in the chat. Use whenever the user wants to export, save, download, or make a PDF of any content.",
    parameters: {
      type: "OBJECT",
      properties: {
        title: { type: "STRING", description: "Document title." },
        content: {
          type: "STRING",
          description:
            "Complete document body in Markdown: # title, ## sections, ### sub-sections, - bullets, 1. numbered lists, **bold**, *italic*, `code`, > quotes, --- rules.",
        },
      },
      required: ["title", "content"],
    },
  },
  search_web: {
    name: "search_web",
    description:
      "Searches the live web and returns current results (title, URL, snippet). Use this FIRST for any factual question, research request, news, current events, weather, sports scores, prices, release dates, products, or time-sensitive/latest information - then read the best results with fetch_page. You may call it multiple times with refined queries. Never say you lack internet access - call this tool instead.",
    parameters: {
      type: "OBJECT",
      properties: {
        query: { type: "STRING", description: "Search query, concise and specific." },
      },
      required: ["query"],
    },
  },
  search_images: {
    name: "search_images",
    description:
      "Searches the web for real photos/images matching a query and returns direct image URLs shown as a gallery in the chat. Use whenever the user wants to see, find, or show pictures/photos/images of real things (cars, animals, places, people, products, etc.), including 'generate an image of X' for real-world subjects.",
    parameters: {
      type: "OBJECT",
      properties: {
        query: { type: "STRING", description: "What images to find, e.g. 'red sports car mountain road'." },
      },
      required: ["query"],
    },
  },
  fetch_page: {
    name: "fetch_page",
    description:
      "Fetches a public http(s) URL and returns its readable text content. Call this on several search result URLs in the same turn to deeply read and cross-check sources before answering. Use it for full articles, documentation pages, or any page a user links.",
    parameters: {
      type: "OBJECT",
      properties: {
        url: { type: "STRING", description: "Absolute http:// or https:// URL to fetch." },
      },
      required: ["url"],
    },
  },
};

const GEMINI_TOOLS = [
  {
    functionDeclarations: [
      TOOL_PARAMETERS.generate_image,
      TOOL_PARAMETERS.create_pdf,
      TOOL_PARAMETERS.search_web,
      TOOL_PARAMETERS.search_images,
      TOOL_PARAMETERS.fetch_page,
    ],
  },
];

const OPENROUTER_TOOLS = ["generate_image", "create_pdf", "search_web", "search_images", "fetch_page"].map((key) => ({
  type: "function",
  function: {
    name: TOOL_PARAMETERS[key].name,
    description: TOOL_PARAMETERS[key].description,
    parameters: toOpenApiSchema(TOOL_PARAMETERS[key].parameters),
  },
}));

function toOpenApiSchema(schema) {
  const typeMap = { OBJECT: "object", STRING: "string", NUMBER: "number", INTEGER: "integer", BOOLEAN: "boolean", ARRAY: "array" };
  const out = { ...schema, type: typeMap[schema.type] || schema.type };
  if (out.properties) {
    out.properties = Object.fromEntries(Object.entries(out.properties).map(([k, v]) => [k, toOpenApiSchema(v)]));
  }
  return out;
}

const app = express();
app.disable("x-powered-by");

const sessions = new Map();

function loadSessions() {
  try {
    const raw = fs.readFileSync(SESSIONS_FILE, "utf8");
    const list = JSON.parse(raw);
    if (Array.isArray(list)) {
      for (const s of list) {
        if (s && s.id && Array.isArray(s.messages) && Array.isArray(s.history)) {
          sessions.set(s.id, s);
        }
      }
    }
  } catch (err) {
    if (err.code !== "ENOENT") console.error("Could not load sessions:", err.message);
  }
}

function saveSessions() {
  try {
    fs.mkdirSync(DATA_DIR, { recursive: true });
    fs.writeFileSync(SESSIONS_FILE, JSON.stringify([...sessions.values()], null, 2));
  } catch (err) {
    console.error("Could not save sessions:", err.message);
  }
}

loadSessions();

function newId() {
  return crypto.randomUUID();
}

function deriveTitle(message, attachment) {
  let base = String(message || "").replace(/\s+/g, " ").trim();
  if (!base && attachment) base = attachment.name;
  if (!base) return "New chat";
  return base.length > 42 ? base.slice(0, 42).trimEnd() + "…" : base;
}

function friendlyError(err) {
  const msg = String((err && err.message) || err || "Unknown error");
  const low = msg.toLowerCase();
  const status = err && err.status;

  if (status === 402 || low.includes("insufficient credits") || low.includes("never purchased credits") || low.includes("requires more credits") || low.includes("requires at least")) {
    if (/in-flight|in flight/i.test(msg)) {
      return "OpenRouter credit limit reached for concurrent requests. Wait a moment and try again, or add credits at openrouter.ai/settings/credits.";
    }
    return "This request needs OpenRouter credits. Add credits at openrouter.ai/settings/credits, or wait and retry — long chats cost more.";
  }
  if (PROVIDER === "opencode" && (status === 403 || low.includes("free tier can only be used"))) {
    return "OpenCode refused this request: free models may only be used inside the OpenCode app. Add credits or an OpenCode Go plan on the same key, or keep OpenRouter configured as fallback.";
  }
  if (status === 401 || status === 403 || low.includes("invalid api key") || low.includes("unauthenticated") || low.includes("api key not valid")) {
    if (PROVIDER === "openrouter") return "OpenRouter rejected the API key. Check OPENROUTER_API_KEY in your .env file.";
    if (PROVIDER === "opencode") return "OpenCode Console rejected the API key. Check OPENCODE_API_KEY in your .env file.";
    if (PROVIDER === "cloudflare" || low.includes("workers ai") || low.includes("authentication error")) {
      return "Cloudflare Workers AI rejected the token. Check that CLOUDFLARE_API_TOKEN is an active API token with Workers AI permission and CLOUDFLARE_ACCOUNT_ID is correct.";
    }
    return "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file.";
  }
  if (status === 404 || low.includes("model not found") || low.includes("no endpoints found")) {
    if (low.includes("image input")) {
      return "That model cannot read images. Try again, or start a new chat without the image attachment.";
    }
    return `"${TEXT_MODEL}" is not available on this provider. Adjust TEXT_MODEL / IMAGE_MODEL in your .env file.`;
  }
  if (status === 429 || low.includes("429") || low.includes("quota") || low.includes("rate limit") || low.includes("rate_limit") || low.includes("resource exhausted")) {
    if (low.includes("free allocation") || low.includes("workers free plan") || low.includes("daily request") || low.includes("neurons")) {
      return "Cloudflare Workers AI free daily allowance is used up. Try again tomorrow (resets daily), or upgrade/enable paid Workers AI.";
    }
    if (PROVIDER === "opencode" || low.includes("free usage limit")) {
      return "Free AI providers are rate-limited right now (OpenCode free limit reached). Wait for the limit to reset and try again, or add credits / an OpenCode Go plan.";
    }
    return "Free AI providers are rate-limited right now. Wait 1-2 minutes and try again, or add $10 at openrouter.ai/settings/credits to unlock 1000 free requests/day.";
  }
  if (low.includes("fetch failed") || low.includes("enotfound") || low.includes("econnrefused") || low.includes("network") || low.includes("timeout") || low.includes("etimedout")) {
    return "Could not reach the AI provider. Check your internet connection and try again.";
  }
  if (low.includes("safety") || low.includes("blocked") || low.includes("prohibited")) {
    return "The request was blocked by the provider's safety filters. Try rephrasing.";
  }
  return msg.length > 300 ? msg.slice(0, 300) + "…" : msg;
}

function saveGeneratedFile(base64, mimeType) {
  const ext = mimeType === "image/jpeg" ? "jpg" : mimeType === "image/webp" ? "webp" : "png";
  const name = `img-${Date.now()}-${crypto.randomBytes(4).toString("hex")}.${ext}`;
  fs.writeFileSync(path.join(FILES_DIR, name), Buffer.from(base64, "base64"));
  return `/files/${name}`;
}

function persistUpload(file) {
  const extByType = { "application/pdf": "pdf", "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp" };
  const ext = extByType[file.mimetype] || "bin";
  const name = `up-${Date.now()}-${crypto.randomBytes(4).toString("hex")}.${ext}`;
  fs.writeFileSync(path.join(UPLOADS_DIR, name), file.buffer);
  return {
    name: String(file.originalname || "attachment").slice(0, 120),
    url: `/files/uploads/${name}`,
    mime: file.mimetype,
  };
}

function removeFileSafe(filePath) {
  try {
    fs.unlinkSync(filePath);
  } catch (err) {
    if (err.code !== "ENOENT") console.error("File cleanup failed:", err.message);
  }
}

function historyToGemini(history) {
  const contents = [];
  let lastRole = null;

  for (const h of history) {
    if (h.role === "user") {
      contents.push({
        role: "user",
        parts: h.parts.map((p) => (p.type === "text" ? { text: p.text } : { inlineData: { mimeType: p.mime, data: p.data } })),
      });
      lastRole = "user";
    } else if (h.role === "model") {
      contents.push({ role: "model", parts: h.parts.filter((p) => p.type === "text").map((p) => ({ text: p.text })) });
      lastRole = "model";
    } else if (h.role === "toolCall") {
      const part = { functionCall: { id: h.id, name: h.name, args: h.args || {} } };
      if (lastRole === "toolCall" && contents.length) {
        contents[contents.length - 1].parts.push(part);
      } else {
        contents.push({ role: "model", parts: [part] });
      }
      lastRole = "toolCall";
    } else if (h.role === "toolResult") {
      const part = { functionResponse: { id: h.id, name: h.name, response: { output: h.result } } };
      if (lastRole === "toolResult" && contents.length) {
        contents[contents.length - 1].parts.push(part);
      } else {
        contents.push({ role: "user", parts: [part] });
      }
      lastRole = "toolResult";
    }
  }

  return contents;
}

function historyToOpenRouter(history) {
  const messages = [{ role: "system", content: SYSTEM_INSTRUCTION }];

  for (const h of history) {
    if (h.role === "user") {
      const content = [];
      for (const p of h.parts) {
        if (p.type === "text") content.push({ type: "text", text: p.text });
        else if (p.type === "file") {
          content.push({ type: "file", file: { filename: p.name || "document.pdf", file_data: `data:${p.mime};base64,${p.data}` } });
        } else if (p.type === "image") {
          content.push({ type: "image_url", image_url: { url: `data:${p.mime};base64,${p.data}` } });
        }
      }
      messages.push({ role: "user", content });
    } else if (h.role === "model") {
      const text = h.parts
        .filter((p) => p.type === "text")
        .map((p) => p.text)
        .join("\n");
      messages.push({ role: "assistant", content: text });
    } else if (h.role === "toolCall") {
      const call = { id: h.id, type: "function", function: { name: h.name, arguments: JSON.stringify(h.args || {}) } };
      const last = messages[messages.length - 1];
      if (last && last.role === "assistant" && Array.isArray(last.tool_calls)) {
        last.tool_calls.push(call);
      } else {
        messages.push({ role: "assistant", content: null, tool_calls: [call] });
      }
    } else if (h.role === "toolResult") {
      messages.push({ role: "tool", tool_call_id: h.id, content: JSON.stringify(h.result) });
    }
  }

  return messages;
}

function extractText(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((part) => (part && (part.text || (part.type === "text" && part.text))) || "")
      .join("");
  }
  return "";
}

async function geminiTurn(history, opts = {}) {
  const resp = await ai.models.generateContent({
    model: TEXT_MODEL,
    contents: historyToGemini(history),
    config: {
      systemInstruction: SYSTEM_INSTRUCTION,
      tools: opts.noTools ? undefined : GEMINI_TOOLS,
      temperature: 0.8,
    },
  });

  const calls = resp.functionCalls;
  if (calls && calls.length) {
    return {
      text: "",
      toolCalls: calls.map((c) => ({ id: c.id || newId(), name: c.name || "", args: c.args || {} })),
    };
  }
  return { text: String(resp.text || ""), toolCalls: [] };
}

async function openRouterRequest(pathName, body, attempt = 0) {
  const res = await fetch(`${OPENROUTER_BASE}${pathName}`, {
    method: "POST",
    headers: { Authorization: `Bearer ${OPENROUTER_KEY}`, "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(90000),
  });

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const message = (data.error && data.error.message) || `Request failed with status ${res.status}`;
    const inFlight402 = res.status === 402 && /in-flight|in flight/i.test(message);
    const isRateLimit = res.status === 429 || (res.status === 402 && !inFlight402);

    if (isRateLimit) {
      const err = new Error(message);
      err.status = res.status;
      err.rateLimited = true;
      throw err;
    }

    const retryable = attempt < 3 && (inFlight402 || res.status >= 500);
    if (retryable) {
      const retryAfter = Number(res.headers.get("retry-after"));
      let waitMs = 3000 * (attempt + 1);
      if (retryAfter > 0 && retryAfter <= 30) waitMs = retryAfter * 1000;
      if (inFlight402) waitMs = Math.max(waitMs, 2500 * (attempt + 1));
      await new Promise((r) => setTimeout(r, waitMs));
      return openRouterRequest(pathName, body, attempt + 1);
    }
    const err = new Error(message);
    err.status = res.status;
    throw err;
  }
  return data;
}

async function openCodeRequest(pathName, body) {
  if (!OPENCODE_KEY) {
    const err = new Error("No OpenCode API key configured.");
    err.status = 401;
    throw err;
  }
  const res = await fetch(`${OPENCODE_BASE}${pathName}`, {
    method: "POST",
    headers: { Authorization: `Bearer ${OPENCODE_KEY}`, "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(90000),
  });

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const errObj = data.error || {};
    const message = errObj.message || errObj.type || `Request failed with status ${res.status}`;
    const err = new Error(message);
    err.status = res.status;
    err.rateLimited = res.status === 429;
    throw err;
  }
  return data;
}

function historyHasImage(history) {
  return history.some(
    (h) => h.role === "user" && Array.isArray(h.parts) && h.parts.some((p) => p.type === "image")
  );
}

function buildTextModelPool(useVision) {
  const preferred = PROVIDER === "openrouter" ? TEXT_MODEL : "";
  const base = useVision
    ? [VISION_MODEL, preferred, "z-ai/glm-5.3:free", "openrouter/free", "google/gemma-4-31b-it:free"]
    : [
        preferred,
        "z-ai/glm-5.3:free",
        "nvidia/nemotron-3.5-super-vl:free",
        "openrouter/free",
        "google/gemma-4-31b-it:free",
        "nvidia/nemotron-3.5-lightning:free",
      ];
  return [...new Set(base.filter(Boolean))];
}

function parseOpenAiToolMessage(message) {
  const toolCalls = [];
  for (const tc of message.tool_calls || []) {
    let args = {};
    try {
      args = JSON.parse(tc.function && tc.function.arguments ? tc.function.arguments : "{}");
    } catch (err) {
      args = {};
    }
    toolCalls.push({ id: tc.id || newId(), name: (tc.function && tc.function.name) || "", args });
  }
  return { text: extractText(message.content), toolCalls };
}

let lastPollinationsAt = 0;
const POLLINATIONS_MIN_GAP_MS = 46000;

async function pollinationsFetch(body) {
  const waitMs = lastPollinationsAt + POLLINATIONS_MIN_GAP_MS - Date.now();
  if (waitMs > 0) await new Promise((r) => setTimeout(r, waitMs));
  const res = await fetch("https://text.pollinations.ai/openai", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(120000),
  });
  lastPollinationsAt = Date.now();
  const data = await res.json().catch(() => ({}));
  return { res, data };
}

async function pollinationsTurn(history, opts = {}, attempt = 0) {
  let messages = historyToOpenRouter(history);
  messages = messages.map((m) => {
    if (Array.isArray(m.content)) {
      const text = m.content
        .filter((p) => p.type === "text")
        .map((p) => p.text)
        .join("\n");
      return { ...m, content: text || "[image omitted - vision unavailable in fallback]" };
    }
    return m;
  });

  const baseBody = {
    messages,
    temperature: 0.8,
    max_tokens: Number(process.env.MAX_TOKENS) || 4096,
  };
  if (!opts.noTools) baseBody.tools = OPENROUTER_TOOLS;

  let res, data;
  try {
    ({ res, data } = await pollinationsFetch(baseBody));
  } catch (err) {
    if (attempt < 4) {
      await new Promise((r) => setTimeout(r, 2000 * (attempt + 1)));
      return pollinationsTurn(history, opts, attempt + 1);
    }
    throw new Error("The free backup chat service is unreachable.");
  }

  if (res.ok) {
    const message = (data.choices && data.choices[0] && data.choices[0].message) || {};
    return parseOpenAiToolMessage(message);
  }

  const msg = (data.error && data.error.message) || `status ${res.status}`;
  const isRate = res.status === 402 || res.status === 429;
  const isBadModel = res.status === 400 && /invalid model|bad_request/i.test(msg);
  const isServerError = res.status >= 500;
  const canRetry = attempt < 4;

  if (!canRetry) {
    if (isRate) throw new Error(`Free backup chat is rate-limited. Wait about a minute and try again. (${msg})`);
    throw new Error(`Free backup chat: ${msg}`);
  }

  if (isRate) {
    const m = msg.match(/(?:retry after|after)\s+(\d+)/i);
    const secs = m ? Math.min(60, Math.max(20, Number(m[1]))) : 46;
    await new Promise((r) => setTimeout(r, secs * 1000 + 1500));
    return pollinationsTurn(history, opts, attempt + 1);
  }

  if (isBadModel && !opts.noTools) {
    return pollinationsTurn(history, { ...opts, noTools: true }, attempt + 1);
  }

  if (isServerError || isBadModel) {
    await new Promise((r) => setTimeout(r, 3000 * (attempt + 1)));
    const nextOpts = isBadModel ? { ...opts, noTools: true } : opts;
    return pollinationsTurn(history, nextOpts, attempt + 1);
  }

  await new Promise((r) => setTimeout(r, 2000 * (attempt + 1)));
  return pollinationsTurn(history, opts, attempt + 1);
}

async function openRouterTurn(history, opts = {}) {
  const useVision = historyHasImage(history);
  const pool = buildTextModelPool(useVision);
  const messages = historyToOpenRouter(history);
  let lastErr = null;
  let rateLimited = false;

  for (const model of pool) {
    try {
      const body = {
        model,
        messages,
        temperature: 0.8,
        max_tokens: Number(process.env.MAX_TOKENS) || 4096,
      };
      if (!opts.noTools) body.tools = OPENROUTER_TOOLS;
      const data = await openRouterRequest("/chat/completions", body);
      const message = (data.choices && data.choices[0] && data.choices[0].message) || {};
      return parseOpenAiToolMessage(message);
    } catch (err) {
      lastErr = err;
      if (err.rateLimited || err.status === 429 || err.status === 402 || err.status === 404 || err.status === 400) {
        rateLimited = true;
        continue;
      }
      if (err.status >= 500) continue;
      throw err;
    }
  }

  if (rateLimited || lastErr) {
    try {
      return await pollinationsTurn(history, opts);
    } catch (pollErr) {
      const detail = pollErr && pollErr.message ? pollErr.message : "unknown error";
      throw new Error(
        "All free AI providers are rate-limited right now. Wait 1-2 minutes and try again. " +
          "For uninterrupted use, add $10 at openrouter.ai/settings/credits (unlocks 1000 free requests/day). " +
          `Backup also failed: ${detail}`
      );
    }
  }
  throw lastErr || new Error("No AI model available.");
}

async function openCodeTurn(history, opts = {}) {
  const messages = historyToOpenRouter(history);
  const useVision = historyHasImage(history);
  const models = [...new Set([TEXT_MODEL, "mimo-v2.6-flash-free", ...(useVision ? [VISION_MODEL] : [])])];
  let lastErr = null;

  for (const model of models) {
    try {
      const body = {
        model,
        messages,
        temperature: 0.8,
        max_tokens: Number(process.env.MAX_TOKENS) || 4096,
      };
      if (!opts.noTools) body.tools = OPENROUTER_TOOLS;
      const data = await openCodeRequest("/chat/completions", body);
      const message = (data.choices && data.choices[0] && data.choices[0].message) || {};
      return parseOpenAiToolMessage(message);
    } catch (err) {
      lastErr = err;
      if (err.status === 400 && !opts.noTools) {
        return openCodeTurn(history, { ...opts, noTools: true });
      }
      if (err.status === 429 || err.status === 403 || err.status === 404 || err.status >= 500) continue;
      throw err;
    }
  }

  throw lastErr || new Error("No AI model available.");
}

async function cloudflareRequest(pathName, body) {
  if (!CLOUDFLARE_READY) {
    const err = new Error("Cloudflare Workers AI is not configured.");
    err.status = 401;
    throw err;
  }
  const res = await fetch(`${CLOUDFLARE_AI_BASE}${pathName}`, {
    method: "POST",
    headers: { Authorization: `Bearer ${CLOUDFLARE_API_TOKEN}`, "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(90000),
  });

  const data = await res.json().catch(() => ({}));
  const first = data.errors && data.errors[0];
  if (!res.ok || data.success === false) {
    const message =
      (first && first.message) || (data.error && data.error.message) || `Request failed with status ${res.status}`;
    const err = new Error(message);
    err.status = res.status >= 400 ? res.status : 502;
    err.rateLimited = res.status === 429 || /free allocation|daily|quota|neurons|free plan|limit/i.test(message);
    throw err;
  }
  return data;
}

async function cloudflareTurn(history, opts = {}) {
  const model = PROVIDER === "cloudflare" ? TEXT_MODEL : CLOUDFLARE_TEXT_MODEL;
  const body = {
    model,
    messages: historyToOpenRouter(history),
    temperature: 0.8,
    max_tokens: Number(process.env.MAX_TOKENS) || 4096,
  };
  if (!opts.noTools) body.tools = OPENROUTER_TOOLS;
  try {
    const data = await cloudflareRequest("/v1/chat/completions", body);
    const message = (data.choices && data.choices[0] && data.choices[0].message) || {};
    return parseOpenAiToolMessage(message);
  } catch (err) {
    if (err.status === 400 && !opts.noTools) return cloudflareTurn(history, { ...opts, noTools: true });
    throw err;
  }
}

async function geminiGenerateImage(prompt, ratio) {
  const failures = [];

  try {
    const resp = await ai.models.generateImages({
      model: IMAGE_MODEL,
      prompt,
      config: { numberOfImages: 1, aspectRatio: ratio, outputMimeType: "image/png" },
    });
    const entry = resp.generatedImages && resp.generatedImages[0];
    const img = entry && entry.image;
    if (img && img.imageBytes) {
      return { base64: img.imageBytes, mimeType: img.mimeType || "image/png" };
    }
    failures.push(`${IMAGE_MODEL}: no image returned${entry && entry.raiFilteredReason ? ` (${entry.raiFilteredReason})` : ""}`);
  } catch (err) {
    failures.push(`${IMAGE_MODEL}: ${err.message}`);
  }

  try {
    const resp = await ai.models.generateContent({
      model: IMAGE_FALLBACK_MODEL,
      contents: [{ role: "user", parts: [{ text: `Generate an image with aspect ratio ${ratio}. Prompt: ${prompt}` }] }],
      config: { responseModalities: [Modality.TEXT, Modality.IMAGE] },
    });
    const parts = (resp.candidates && resp.candidates[0] && resp.candidates[0].content && resp.candidates[0].content.parts) || [];
    const part = parts.find((p) => p.inlineData && p.inlineData.data);
    if (part) {
      return { base64: part.inlineData.data, mimeType: part.inlineData.mimeType || "image/png" };
    }
    failures.push(`${IMAGE_FALLBACK_MODEL}: no image part returned`);
  } catch (err) {
    failures.push(`${IMAGE_FALLBACK_MODEL}: ${err.message}`);
  }

  throw new Error("Image generation failed - " + failures.join(" | "));
}

async function openRouterGenerateImage(prompt, ratio) {
  const models = [...new Set([IMAGE_MODEL, IMAGE_FALLBACK_MODEL])];
  const failures = [];

  for (const model of models) {
    try {
      const data = await openRouterRequest("/images", { model, prompt, aspect_ratio: ratio });
      const item = data.data && data.data[0];

      if (item && item.b64_json) {
        return { base64: item.b64_json, mimeType: item.media_type || "image/png" };
      }
      if (item && item.url) {
        const imgRes = await fetch(item.url);
        if (!imgRes.ok) throw new Error(`${model}: could not download the generated image`);
        const buf = Buffer.from(await imgRes.arrayBuffer());
        return { base64: buf.toString("base64"), mimeType: item.media_type || imgRes.headers.get("content-type") || "image/png" };
      }
      throw new Error(`${model}: no image returned`);
    } catch (err) {
      failures.push(err.message);
    }
  }

  throw new Error("Image generation failed - " + failures.join(" | "));
}

async function pollinationsGenerateImage(prompt, ratio) {
  const dims = RATIO_DIMS[ratio] || RATIO_DIMS["1:1"];
  const seed = Math.floor(Math.random() * 1e9);
  const url =
    "https://image.pollinations.ai/prompt/" +
    encodeURIComponent(prompt) +
    `?width=${dims[0]}&height=${dims[1]}&nologo=true&seed=${seed}`;

  let lastErr = null;
  for (let attempt = 0; attempt < 5; attempt++) {
    if (attempt > 0) {
      const waitSec = Math.min(12, 3 * attempt);
      await new Promise((r) => setTimeout(r, waitSec * 1000));
    }
    try {
      const res = await fetch(url, { signal: AbortSignal.timeout(75000) });
      if (!res.ok) {
        const retryAfter = Number(res.headers.get("retry-after"));
        lastErr = new Error(`Free image service returned status ${res.status}.`);
        if (res.status === 429 || res.status === 503 || res.status === 402) {
          const waitSec = retryAfter > 0 && retryAfter <= 25 ? retryAfter : Math.min(15, 4 * (attempt + 1));
          await new Promise((r) => setTimeout(r, waitSec * 1000));
        }
        continue;
      }
      const ct = res.headers.get("content-type") || "";
      if (!ct.includes("image")) {
        lastErr = new Error(`Free image service returned unexpected type ${ct.split(";")[0]}.`);
        continue;
      }
      const buf = Buffer.from(await res.arrayBuffer());
      if (buf.length < 1000) {
        lastErr = new Error("Free image service returned an empty image.");
        continue;
      }
      const mimeType = ct.includes("png") ? "image/png" : ct.includes("webp") ? "image/webp" : "image/jpeg";
      return { base64: buf.toString("base64"), mimeType };
    } catch (err) {
      if (err.name === "TimeoutError" || err.name === "AbortError") {
        lastErr = new Error("Free image service timed out.");
      } else {
        lastErr = new Error("Free image service is unreachable.");
      }
    }
  }
  throw lastErr || new Error("Free image service failed.");
}

async function cloudflareGenerateImage(prompt) {
  const data = await cloudflareRequest(`/run/${CLOUDFLARE_IMAGE_MODEL}`, { prompt, steps: 4 });
  const b64 = data.result && data.result.image;
  if (!b64) throw new Error("Cloudflare Workers AI returned no image.");
  return { base64: b64, mimeType: "image/jpeg" };
}

async function generateImage(prompt, aspectRatio) {
  const ratio = ASPECT_RATIOS.includes(aspectRatio) ? aspectRatio : "1:1";
  if (PROVIDER === "gemini") return geminiGenerateImage(prompt, ratio);

  const failures = [];
  try {
    return await pollinationsGenerateImage(prompt, ratio);
  } catch (err) {
    failures.push(`Pollinations: ${err.message}`);
  }
  if (OPENROUTER_KEY) {
    try {
      return await openRouterGenerateImage(prompt, ratio);
    } catch (err) {
      failures.push(`OpenRouter: ${err.message}`);
    }
  }
  if (CLOUDFLARE_READY) {
    try {
      return await cloudflareGenerateImage(prompt);
    } catch (err) {
      failures.push(`Cloudflare: ${err.message}`);
    }
  }
  if (GEMINI_KEY) {
    try {
      return await geminiGenerateImage(prompt, ratio);
    } catch (err) {
      failures.push(`Gemini: ${err.message}`);
    }
  }
  throw new Error("Image generation failed. " + failures.join(" | "));
}

function writeRichText(doc, line, width) {
  const tokens = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*\n]+\*)/g;
  let last = 0;
  let m;
  while ((m = re.exec(line)) !== null) {
    if (m.index > last) tokens.push({ text: line.slice(last, m.index), style: "normal" });
    const tok = m[0];
    if (tok.startsWith("**")) tokens.push({ text: tok.slice(2, -2), style: "bold" });
    else if (tok.startsWith("`")) tokens.push({ text: tok.slice(1, -1), style: "code" });
    else tokens.push({ text: tok.slice(1, -1), style: "italic" });
    last = m.index + tok.length;
  }
  if (last < line.length) tokens.push({ text: line.slice(last), style: "normal" });
  if (!tokens.length) {
    doc.text("");
    return;
  }
  tokens.forEach((t, i) => {
    const isLast = i === tokens.length - 1;
    if (t.style === "bold") doc.font("Helvetica-Bold");
    else if (t.style === "code") doc.font("Courier");
    else if (t.style === "italic") doc.font("Helvetica-Oblique");
    else doc.font("Helvetica");
    doc.text(t.text, { width, continued: !isLast, lineGap: 2 });
  });
}

function renderPdfBody(doc, title, content) {
  const left = doc.page.margins.left;
  const right = doc.page.width - doc.page.margins.right;
  const width = right - left;

  doc.rect(0, 0, doc.page.width, 7).fill("#4f46e5");

  doc.y = 56;
  doc.x = left;
  doc.fillColor("#111827").font("Helvetica-Bold").fontSize(24).text(title, { width, lineGap: 3 });
  doc.moveDown(0.35);
  doc
    .fillColor("#6b7280")
    .font("Helvetica")
    .fontSize(9.5)
    .text(`Generated ${new Date().toLocaleString()}  ·  Lumina AI Chatbot`, { width });
  doc.moveDown(0.55);

  const divY = doc.y + 2;
  doc.moveTo(left, divY).lineTo(right, divY).lineWidth(1).strokeColor("#e5e7eb").stroke();
  doc.y = divY + 16;
  doc.x = left;

  const lines = String(content || "").replace(/\r\n/g, "\n").split("\n");
  let listCounter = 0;
  let lastWasBlank = true;

  for (const rawLine of lines) {
    const line = rawLine.replace(/\s+$/, "");
    if (!line.trim()) {
      if (!lastWasBlank) doc.moveDown(0.45);
      lastWasBlank = true;
      listCounter = 0;
      continue;
    }
    lastWasBlank = false;

    const heading = /^(#{1,6})\s+(.*)$/.exec(line.trim());
    if (heading) {
      const level = heading[1].length;
      const text = heading[2].replace(/\[([^\]]+)\]\([^)]*\)/g, "$1").replace(/!\[[^\]]*\]\([^)]*\)/g, "");
      doc.moveDown(level <= 2 ? 0.55 : 0.35);
      if (level === 1) doc.fillColor("#1f2937").font("Helvetica-Bold").fontSize(20);
      else if (level === 2) doc.fillColor("#312e81").font("Helvetica-Bold").fontSize(16);
      else doc.fillColor("#374151").font("Helvetica-Bold").fontSize(13.5);
      doc.text(text, { width, lineGap: 2 });
      doc.fillColor("#1f2937").moveDown(0.25);
      continue;
    }

    if (/^(-{3,}|\*{3,}|_{3,})$/.test(line.trim())) {
      const y = doc.y + 8;
      doc.moveTo(left, y).lineTo(right, y).lineWidth(0.8).strokeColor("#d1d5db").stroke();
      doc.y = y + 12;
      doc.x = left;
      continue;
    }

    const quote = /^>\s?(.*)$/.exec(line);
    if (quote) {
      doc.fillColor("#6b7280").font("Helvetica-Oblique").fontSize(11);
      doc.text(quote[1], { width: width - 14, indent: 12, lineGap: 2 });
      doc.fillColor("#1f2937");
      continue;
    }

    const bullet = /^\s*[-*+]\s+(.*)$/.exec(line);
    if (bullet) {
      listCounter = 0;
      doc.fillColor("#1f2937").font("Helvetica").fontSize(11.5);
      writeRichText(doc, "•  " + bullet[1], width - 6);
      continue;
    }

    const numbered = /^\s*(\d+)[.)]\s+(.*)$/.exec(line);
    if (numbered) {
      listCounter = Number(numbered[1]);
      doc.fillColor("#1f2937").font("Helvetica").fontSize(11.5);
      writeRichText(doc, `${listCounter}.  ${numbered[2]}`, width - 6);
      continue;
    }

    if (line.trim().startsWith("|")) {
      const cells = line
        .trim()
        .replace(/^\|/, "")
        .replace(/\|$/, "")
        .split("|")
        .map((c) => c.trim());
      if (cells.every((c) => /^:?-{2,}:?$/.test(c))) continue;
      doc.fillColor("#374151").font("Helvetica").fontSize(10);
      doc.text(cells.join("   ·   "), { width, lineGap: 2 });
      continue;
    }

    const cleaned = line
      .replace(/!\[([^\]]*)\]\([^)]*\)/g, "($1)")
      .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, "$1 ($2)");
    doc.fillColor("#1f2937").font("Helvetica").fontSize(11.5);
    writeRichText(doc, cleaned, width);
  }

  doc.moveDown(1);
  doc.fillColor("#9ca3af").font("Helvetica").fontSize(8.5).text("— End of document —", { width, align: "center" });
}

function createPdf(title, content) {
  const safeTitle = String(title || "Document").trim().slice(0, 140) || "Document";
  const name = `doc-${Date.now()}-${crypto.randomBytes(4).toString("hex")}.pdf`;
  const filePath = path.join(FILES_DIR, name);

  return new Promise((resolve, reject) => {
    let settled = false;
    const fail = (err) => {
      if (!settled) {
        settled = true;
        reject(err);
      }
    };
    try {
      const doc = new PDFDocument({
        size: "A4",
        margin: 56,
        info: { Title: safeTitle, Author: "Lumina AI Chatbot", Creator: "Lumina AI Chatbot" },
      });
      const stream = fs.createWriteStream(filePath);
      doc.pipe(stream);
      renderPdfBody(doc, safeTitle, content);
      doc.end();
      stream.on("finish", () => {
        if (!settled) {
          settled = true;
          resolve({ url: `/files/${name}`, title: safeTitle });
        }
      });
      stream.on("error", fail);
      doc.on("error", fail);
    } catch (err) {
      fail(err);
    }
  });
}

const BROWSER_UA =
  "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

function decodeBingUrl(href) {
  try {
    const clean = String(href || "").replace(/&amp;/g, "&");
    const m = clean.match(/[?&]u=a1([^&]+)/);
    if (!m) return clean;
    let b64 = m[1].replace(/-/g, "+").replace(/_/g, "/");
    while (b64.length % 4) b64 += "=";
    const decoded = Buffer.from(b64, "base64").toString("utf8");
    return /^https?:\/\//i.test(decoded) ? decoded : clean;
  } catch (err) {
    return String(href || "");
  }
}

function stripHtml(html) {
  return String(html || "")
    .replace(/<script[\s\S]*?<\/script>/gi, " ")
    .replace(/<style[\s\S]*?<\/style>/gi, " ")
    .replace(/<noscript[\s\S]*?<\/noscript>/gi, " ")
    .replace(/<!--[\s\S]*?-->/g, " ")
    .replace(/<\/(p|div|h[1-6]|li|tr|br|section|article)>/gi, "\n")
    .replace(/<[^>]+>/g, " ")
    .replace(/&nbsp;/g, " ")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&#x27;/gi, "'")
    .replace(/[ \t]+/g, " ")
    .replace(/\n\s*\n+/g, "\n\n")
    .trim();
}

async function searchImages(query) {
  const q = String(query || "").trim();
  if (!q) throw new Error("Empty image search query.");

  const url = `https://www.bing.com/images/search?q=${encodeURIComponent(q)}&form=HDRSC2`;
  let res;
  try {
    res = await fetch(url, {
      headers: {
        "User-Agent": BROWSER_UA,
        Accept: "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9",
      },
      signal: AbortSignal.timeout(12000),
    });
  } catch (err) {
    if (err.name === "TimeoutError" || err.name === "AbortError") {
      throw new Error("Image search timed out. Please try again.");
    }
    throw new Error("Could not reach the image search service. Check your internet connection.");
  }
  if (!res.ok) throw new Error(`Image search failed with status ${res.status}.`);
  const html = await res.text();

  const urls = [];
  const seen = new Set();
  const re = /murl&quot;:&quot;(https?:\/\/[^&]+)&quot;/g;
  let m;
  while ((m = re.exec(html)) !== null) {
    const u = m[1].replace(/\\u002f/gi, "/").replace(/\\\//g, "/");
    if (seen.has(u)) continue;
    if (!/^https?:\/\//i.test(u)) continue;
    seen.add(u);
    urls.push(u);
    if (urls.length >= 6) break;
  }

  if (!urls.length) throw new Error("No images found for that query. Try different wording.");
  return { status: "success", query: q, images: urls, count: urls.length };
}

async function searchWeb(query) {
  const q = String(query || "").trim();
  if (!q) throw new Error("Empty search query.");

  const url = `https://www.bing.com/search?q=${encodeURIComponent(q)}&setlang=en&count=10`;
  let res;
  try {
    res = await fetch(url, {
      headers: {
        "User-Agent": BROWSER_UA,
        Accept: "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9",
      },
      signal: AbortSignal.timeout(12000),
    });
  } catch (err) {
    if (err.name === "TimeoutError" || err.name === "AbortError") {
      throw new Error("The web search timed out. Please try again.");
    }
    throw new Error("Could not reach the search engine. Check your internet connection and try again.");
  }
  if (!res.ok) throw new Error(`Search failed with status ${res.status}.`);
  const html = await res.text();

  const blocks = html.match(/<li class="b_algo"[\s\S]*?<\/li>/gi) || [];
  const results = [];
  for (const block of blocks.slice(0, 8)) {
    const titleM = block.match(/<h2><a[^>]*>([\s\S]*?)<\/a>/i);
    const hrefM = block.match(/<h2><a[^>]+href="([^"]+)"/i);
    const snipM = block.match(/<p[^>]*>([\s\S]*?)<\/p>/i);
    if (!titleM || !hrefM) continue;
    const title = stripHtml(titleM[1]).slice(0, 160);
    const snippet = snipM ? stripHtml(snipM[1]).slice(0, 280) : "";
    const link = decodeBingUrl(hrefM[1]);
    if (title && link) results.push({ title, url: link, snippet });
  }

  if (!results.length) {
    throw new Error("No search results were returned. Try a different query.");
  }
  return { status: "success", query: q, results, count: results.length };
}

function isPrivateHost(hostname) {
  const h = String(hostname || "").toLowerCase().replace(/^\[|\]$/g, "");
  if (!h || h === "localhost" || h.endsWith(".localhost") || h.endsWith(".local") || h.endsWith(".internal")) return true;
  if (/^127\./.test(h) || /^10\./.test(h) || /^192\.168\./.test(h) || /^169\.254\./.test(h) || h === "0.0.0.0" || h === "::1") return true;
  if (/^172\.(1[6-9]|2\d|3[01])\./.test(h)) return true;
  return false;
}

async function fetchPage(rawUrl) {
  const urlStr = String(rawUrl || "").trim();
  let parsed;
  try {
    parsed = new URL(urlStr);
  } catch (err) {
    throw new Error("Invalid URL. Provide an absolute http:// or https:// URL.");
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("Only http and https URLs are allowed.");
  }
  if (isPrivateHost(parsed.hostname)) {
    throw new Error("Fetching internal/private hosts is not allowed.");
  }

  let res;
  try {
    res = await fetch(parsed.href, {
      headers: { "User-Agent": BROWSER_UA, Accept: "text/html,application/xhtml+xml,text/plain,*/*" },
      redirect: "follow",
      signal: AbortSignal.timeout(15000),
    });
  } catch (err) {
    if (err.name === "TimeoutError" || err.name === "AbortError") {
      throw new Error("The page took too long to load. It may be down or blocking automated access.");
    }
    throw new Error("Could not reach that URL. Check the link and try again.");
  }
  if (!res.ok) throw new Error(`Page fetch failed with status ${res.status}.`);

  const contentType = (res.headers.get("content-type") || "").toLowerCase();
  if (contentType && !/text\/html|text\/plain|application\/xhtml|text\/markdown|application\/json/.test(contentType)) {
    throw new Error(`Cannot read this content type: ${contentType.split(";")[0]}.`);
  }

  const buf = Buffer.from(await res.arrayBuffer());
  if (buf.length > 1024 * 1024) {
    throw new Error("Page is too large to read (over 1 MB).");
  }

  let text;
  if (/json/.test(contentType)) {
    text = buf.toString("utf8");
  } else {
    text = stripHtml(buf.toString("utf8"));
  }
  text = text.slice(0, 8000).trim();
  if (!text) throw new Error("The page had no readable text content.");
  return { status: "success", url: parsed.href, title: "", text, chars: text.length };
}

async function executeTool(call, artifacts) {
  const name = call.name;
  const args = call.args || {};

  if (name === "generate_image") {
    const prompt = String(args.prompt || "").trim();
    if (!prompt) return { status: "error", error: "The prompt was empty." };
    const { base64, mimeType } = await generateImage(prompt, args.aspect_ratio);
    const url = saveGeneratedFile(base64, mimeType);
    artifacts.images.push({ url, prompt });
    artifacts.files.push(path.join(FILES_DIR, path.basename(url)));
    return { status: "success", url, message: "Image generated and displayed in the chat with a download button." };
  }

  if (name === "create_pdf") {
    const title = String(args.title || "Document").trim() || "Document";
    const content = String(args.content || "").trim();
    if (!content) return { status: "error", error: "The document content was empty." };
    const { url } = await createPdf(title, content);
    artifacts.pdfs.push({ url, title });
    artifacts.files.push(path.join(FILES_DIR, path.basename(url)));
    return { status: "success", url, title, message: "PDF created; a download link is shown in the chat." };
  }

  if (name === "search_web") {
    return await searchWeb(args.query);
  }

  if (name === "search_images") {
    return await searchImages(args.query);
  }

  if (name === "fetch_page") {
    return await fetchPage(args.url);
  }

  return { status: "error", error: `Unknown tool: ${name}` };
}

function trimToolResult(result) {
  if (!result || typeof result !== "object") return result;
  if (result.status !== "success") return result;
  if (Array.isArray(result.results)) {
    return {
      status: "success",
      query: result.query,
      count: result.count,
      results: result.results.map((r) => ({
        title: String(r.title || "").slice(0, 120),
        url: r.url,
        snippet: String(r.snippet || "").slice(0, 220),
      })),
    };
  }
  if (typeof result.text === "string") {
    return {
      status: "success",
      url: result.url,
      chars: result.chars,
      text: result.text.slice(0, 3000),
    };
  }
  return result;
}

function trimHistoryForStorage(history) {
  for (const h of history) {
    if (h.role === "toolResult" && h.result && h.result.status === "success") {
      if (Array.isArray(h.result.images) && h.result.query !== undefined) {
        h.result = {
          status: "success",
          query: h.result.query,
          count: h.result.count,
          images: h.result.images.slice(0, 6),
        };
      } else {
        h.result = trimToolResult(h.result);
      }
    }
  }
}

async function modelTurn(history, opts = {}) {
  const order =
    PROVIDER === "openrouter"
      ? ["openrouter", "cloudflare", "opencode", "gemini"]
      : PROVIDER === "gemini"
        ? ["gemini", "opencode", "cloudflare", "openrouter"]
        : PROVIDER === "cloudflare"
          ? ["cloudflare", "opencode", "openrouter", "gemini"]
          : ["opencode", "cloudflare", "openrouter", "gemini"];

  let lastErr = null;
  for (const p of order) {
    if (p === "openrouter" && !OPENROUTER_KEY) continue;
    if (p === "opencode" && !OPENCODE_KEY) continue;
    if (p === "cloudflare" && !CLOUDFLARE_READY) continue;
    if (p === "gemini" && !GEMINI_KEY) continue;
    try {
      const turn =
        p === "openrouter"
          ? await openRouterTurn(history, opts)
          : p === "opencode"
            ? await openCodeTurn(history, opts)
            : p === "cloudflare"
              ? await cloudflareTurn(history, opts)
              : await geminiTurn(history, opts);
      console.log(`[chat] answered by provider: ${p}`);
      return turn;
    } catch (err) {
      console.warn(`[chat] provider ${p} failed: ${err.message}`);
      lastErr = err;
    }
  }
  throw lastErr || new Error("No AI model available.");
}

async function runModelTurn(session) {
  const artifacts = { images: [], pdfs: [], files: [], imageResults: [] };
  let text = "";
  let usedTools = false;

  try {
    const MAX_TOOL_ROUNDS = 10;
    for (let i = 0; i < MAX_TOOL_ROUNDS; i++) {
      const turn = await modelTurn(session.history);

      if (turn.toolCalls && turn.toolCalls.length) {
        usedTools = true;
        for (const tc of turn.toolCalls) {
          session.history.push({ role: "toolCall", id: tc.id, name: tc.name, args: tc.args });
        }
        const results = await Promise.all(
          turn.toolCalls.map(async (tc) => {
            try {
              return await executeTool(tc, artifacts);
            } catch (err) {
              const msg = String((err && err.message) || err || "The tool failed.");
              return { status: "error", error: msg.length > 300 ? msg.slice(0, 300) + "…" : msg };
            }
          })
        );
        for (let j = 0; j < turn.toolCalls.length; j++) {
          const tc = turn.toolCalls[j];
          const result = results[j];
          if (result && result.status === "success" && Array.isArray(result.images)) {
            artifacts.imageResults.push({ query: result.query || tc.args.query || "", urls: result.images });
          }
          session.history.push({ role: "toolResult", id: tc.id, name: tc.name, result });
        }
        continue;
      }

      text = String(turn.text || "").trim();
      if (text) break;
      if (i < MAX_TOOL_ROUNDS - 1) {
        console.warn("[chat] empty model turn, retrying", i + 1);
        continue;
      }
      break;
    }

    if (!text && usedTools) {
      for (let attempt = 0; attempt < 2 && !text; attempt++) {
        const finalTurn = await modelTurn(session.history, { noTools: true });
        text = String(finalTurn.text || "").trim();
        if (!text) console.warn("[chat] empty final turn, retry", attempt + 1);
      }
    }
  } catch (err) {
    err.artifacts = artifacts;
    throw err;
  }

  if (!text) {
    if (artifacts.pdfs.length) {
      const last = artifacts.pdfs[artifacts.pdfs.length - 1];
      text = `Your PDF **${last.title}** is ready - use the **Download** button above to save it.`;
    } else if (artifacts.images.length) {
      text = "Here's your image - use **Download Image** to save it.";
    } else if (artifacts.imageResults.length) {
      text = "Here are the images I found - click any to open the full size.";
    } else {
      text = "I could not produce a response that time. Please try again.";
    }
  }

  trimHistoryForStorage(session.history);

  return { reply: text, images: artifacts.images, pdfs: artifacts.pdfs, imageResults: artifacts.imageResults };
}

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: MAX_FILE_BYTES, files: 1 },
  fileFilter: (req, file, cb) => {
    if (!ALLOWED_TYPES.includes(file.mimetype)) {
      cb(new Error("Unsupported file type. Allowed: PDF, PNG, JPG or WEBP."));
      return;
    }
    cb(null, true);
  },
});

app.use((req, res, next) => {
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("X-Frame-Options", "DENY");
  res.setHeader("Referrer-Policy", "no-referrer");
  next();
});
app.use(cors());
app.use(express.json({ limit: "1mb" }));
app.use(express.static(PUBLIC_DIR));
app.use("/files", express.static(FILES_DIR, { dotfiles: "deny", index: false }));

app.get("/api/health", (req, res) => {
  res.json({
    ok: true,
    provider: PROVIDER || null,
    apiKeySet: Boolean(API_KEY),
    cloudflareReady: CLOUDFLARE_READY,
    textModel: TEXT_MODEL,
    imageModel: IMAGE_MODEL,
  });
});

app.get("/api/sessions", (req, res) => {
  const list = [...sessions.values()]
    .filter((s) => s.messages.length > 0)
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .map((s) => ({
      id: s.id,
      title: s.title,
      createdAt: s.createdAt,
      updatedAt: s.updatedAt,
      messageCount: s.messages.length,
    }));
  res.json({ sessions: list });
});

app.get("/api/sessions/:id", (req, res) => {
  const session = sessions.get(req.params.id);
  if (!session) {
    res.status(404).json({ error: "Chat not found." });
    return;
  }
  res.json({ id: session.id, title: session.title, messages: session.messages });
});

app.delete("/api/sessions/:id", (req, res) => {
  if (!sessions.delete(req.params.id)) {
    res.status(404).json({ error: "Chat not found." });
    return;
  }
  saveSessions();
  res.json({ ok: true });
});

app.post("/api/chat", upload.single("file"), async (req, res) => {
  if (!API_KEY) {
    res.status(500).json({
      error:
        "No API key configured. Copy .env.example to .env, then set OPENCODE_API_KEY, OPENROUTER_API_KEY, CLOUDFLARE_API_TOKEN + CLOUDFLARE_ACCOUNT_ID, or GEMINI_API_KEY and restart the server.",
    });
    return;
  }

  const message = String(req.body.message || "").trim();
  const file = req.file;
  if (!message && !file) {
    res.status(400).json({ error: "Write a message or attach a file first." });
    return;
  }

  let sessionId = String(req.body.sessionId || "").trim();
  if (!/^[A-Za-z0-9_-]{6,64}$/.test(sessionId)) sessionId = newId();

  let session = sessions.get(sessionId);
  let created = false;
  if (!session) {
    session = {
      id: sessionId,
      title: "New chat",
      createdAt: Date.now(),
      updatedAt: Date.now(),
      history: [],
      messages: [],
    };
    sessions.set(sessionId, session);
    created = true;
  }

  const historyParts = [];
  let attachment = null;
  let extractedText = "";

  if (file && file.mimetype === "application/pdf") {
    const parser = new PDFParse({ data: file.buffer });
    try {
      const result = await parser.getText();
      extractedText = String((result && result.text) || "").replace(/\s+/g, " ").trim().slice(0, 24000);
    } catch (err) {
      console.error("PDF extract failed:", err.message);
      extractedText = "";
    } finally {
      try { await parser.destroy(); } catch (e) {}
    }
  }

  if (file && file.mimetype === "application/pdf") {
    if (extractedText) {
      const docBlock = `[Attached PDF document: ${file.originalname}]\n\n${extractedText}`;
      historyParts.push({ type: "text", text: message ? `${message}\n\n${docBlock}` : `Please read and analyze this document.\n\n${docBlock}` });
    } else {
      const note = `[Attached PDF: ${file.originalname} - automatic text extraction failed. Ask the user to paste the text if needed.]`;
      historyParts.push({ type: "text", text: message ? `${message}\n\n${note}` : note });
    }
  } else {
    if (message) historyParts.push({ type: "text", text: message });
    if (file) historyParts.push({ type: "image", mime: file.mimetype, data: file.buffer.toString("base64"), name: file.originalname });
  }

  if (file) {
    try {
      attachment = persistUpload(file);
    } catch (err) {
      console.error("Upload save failed:", err.message);
    }
  }

  const historyBefore = session.history.length;
  const messagesBefore = session.messages.length;

  session.history.push({ role: "user", parts: historyParts });
  session.messages.push({
    role: "user",
    text: message,
    attachments: attachment ? [attachment] : [],
    images: [],
    pdfs: [],
    ts: Date.now(),
  });

  const priorUserMessages = session.messages.slice(0, messagesBefore).filter((m) => m.role === "user").length;
  if (priorUserMessages === 0) session.title = deriveTitle(message, attachment);

  try {
    const result = await runModelTurn(session);
    const modelMessage = {
      role: "model",
      text: result.reply,
      images: result.images,
      pdfs: result.pdfs,
      imageResults: result.imageResults || [],
      attachments: [],
      ts: Date.now(),
    };
    session.history.push({ role: "model", parts: [{ type: "text", text: result.reply }] });
    session.messages.push(modelMessage);
    session.updatedAt = Date.now();
    saveSessions();

    res.json({ sessionId: session.id, title: session.title, message: modelMessage });
  } catch (err) {
    session.history.length = historyBefore;
    session.messages.length = messagesBefore;
    if (created && session.messages.length === 0) sessions.delete(sessionId);
    else saveSessions();

    if (attachment && attachment.url) removeFileSafe(path.join(UPLOADS_DIR, path.basename(attachment.url)));
    if (err.artifacts && Array.isArray(err.artifacts.files)) {
      for (const filePath of err.artifacts.files) removeFileSafe(filePath);
    }

    console.error("[chat] request failed:", err);
    res.status(502).json({ error: friendlyError(err) });
  }
});

app.use("/api", (req, res) => {
  res.status(404).json({ error: "Not found." });
});

app.use((req, res) => {
  res.sendFile(path.join(PUBLIC_DIR, "index.html"));
});

app.use((err, req, res, next) => {
  if (err instanceof multer.MulterError) {
    const msg = err.code === "LIMIT_FILE_SIZE" ? "File is too large. The maximum size is 10 MB." : err.message;
    res.status(413).json({ error: msg });
    return;
  }
  if (err) {
    res.status(400).json({ error: err.message || "Bad request." });
    return;
  }
  next();
});

function startServer(port = PORT) {
  const server = app.listen(port, () => {
    console.log(`Lumina AI Chatbot running at http://localhost:${port}`);
    console.log(`Provider: ${PROVIDER || "none"} | Text model: ${TEXT_MODEL} | Image model: ${IMAGE_MODEL}`);
    if (!API_KEY) {
      console.log("WARNING: no API key configured - copy .env.example to .env and add OPENCODE_API_KEY, OPENROUTER_API_KEY, CLOUDFLARE_API_TOKEN + CLOUDFLARE_ACCOUNT_ID, or GEMINI_API_KEY.");
    }
  });

  const shutdown = () => {
    saveSessions();
    server.close(() => process.exit(0));
    setTimeout(() => process.exit(0), 1500).unref();
  };

  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
  return server;
}

if (require.main === module) {
  startServer();
}

module.exports = { app, startServer, createPdf, saveSessions };

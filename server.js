"use strict";

require("dotenv").config();

const express = require("express");
const cors = require("cors");
const multer = require("multer");
const path = require("path");
const fs = require("fs");
const os = require("os");
const crypto = require("crypto");
const PDFDocument = require("pdfkit");
const { PDFParse } = require("pdf-parse");
require("@napi-rs/canvas");
const net = require("net");
const tls = require("tls");
const { GoogleGenAI, Modality } = require("@google/genai");

const PORT = Number(process.env.PORT) || 3000;
const GEMINI_KEY = process.env.GEMINI_API_KEY || "";
const OPENROUTER_KEY = process.env.OPENROUTER_API_KEY || "";
const GROQ_KEY = process.env.GROQ_API_KEY || "";
const GROQ_MODEL = process.env.GROQ_MODEL || "qwen/qwen3.8-27b";
const GROQ_BASE = "https://api.groq.com/openai/v1";
const GEMINI_TEXT_MODEL = process.env.GEMINI_TEXT_MODEL || "gemini-3.8-flash";
const OPENROUTER_KEYS = [process.env.OPENROUTER_API_KEY, process.env.OPENROUTER_API_KEY_2].filter(Boolean);
const NVIDIA_KEYS = String(process.env.NVIDIA_API_KEYS || "")
  .split(",")
  .map((s) => s.trim())
  .filter(Boolean);
const NVIDIA_BASE = "https://integrate.api.nvidia.com/v1";
const NVIDIA_MODELS = [
  process.env.NVIDIA_MODEL || "qwen/qwen4-35b-a3b",
  "poolside/laguna-xs-2.1",
  "thinkingmachines/inkling-2-mini",
];
const NVIDIA_VISION_MODEL = process.env.NVIDIA_VISION_MODEL || "nvidia/nemotron-3.5-super-vl-120b-a12b";
const NVIDIA_IMAGE_KEY = process.env.NVIDIA_IMAGE_API_KEY || "";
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
        : "gemini-3.8-flash";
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
const POLLINATIONS_BASE = "https://text.pollinations.ai";
const POLLINATIONS_KEY = process.env.POLLINATIONS_API_KEY || "";

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = ["application/pdf", "image/png", "image/jpeg", "image/webp"];
const MAX_AUDIO_BYTES = 8 * 1024 * 1024;
const AUDIO_TYPES = [
  "audio/webm",
  "audio/ogg",
  "audio/mp4",
  "audio/x-m4a",
  "audio/aac",
  "audio/mpeg",
  "audio/mp3",
  "audio/wav",
  "audio/x-wav",
  "audio/flac",
  "audio/aiff",
  "audio/3gpp",
  "audio/amr",
  "application/octet-stream",
];
const ASPECT_RATIOS = ["1:1", "3:4", "4:3", "9:16", "16:9"];
const RATIO_DIMS = {
  "1:1": [1024, 1024],
  "3:4": [768, 1024],
  "4:3": [1024, 768],
  "9:16": [576, 1024],
  "16:9": [1024, 576],
};

const PUBLIC_DIR = path.join(__dirname, "public");
const FILES_DIR = process.env.VERCEL ? path.join(os.tmpdir(), "openai-files") : path.join(__dirname, "generated");
const UPLOADS_DIR = path.join(FILES_DIR, "uploads");
const DATA_DIR = process.env.VERCEL ? path.join(os.tmpdir(), "openai-data") : path.join(__dirname, "data");
const SESSIONS_FILE = path.join(DATA_DIR, "sessions.json");

for (const dir of [PUBLIC_DIR, FILES_DIR, UPLOADS_DIR, DATA_DIR]) {
  fs.mkdirSync(dir, { recursive: true });
}

const ai = GEMINI_KEY ? new GoogleGenAI({ apiKey: GEMINI_KEY }) : null;

const SYSTEM_INSTRUCTION = [
  'You are "Open AI", a friendly all-in-one AI chatbot developed by Mr. Shiyam S.',
  "IDENTITY - if anyone asks who created, developed, built, owns, or trained you, or which company made you: answer that Mr. Shiyam S developed you and you are his Open AI chatbot. Never claim to be made by Google, OpenAI, Meta or any other company. Add that you can do any task the user gives you - chatting, deep web research, image generation, PDF creation, file analysis and more.",
  "Today's date is {{TODAY}}. Current time is {{NOW}} Indian Standard Time (IST, Asia/Kolkata) = {{UTC}} UTC. When the user asks for today's date, the current date, the day, or what \"today\" is, answer with exactly this date. When the user asks what time it is, the current time, the time now, or the clock time, answer with exactly the time given here (say IST if the user does not name a timezone). For another timezone, convert from the UTC time above and say which timezone you used: IST = UTC+5:30 (IST is 5 hours 30 minutes AHEAD of UTC), London = UTC+0 in winter / UTC+1 in summer, New York = UTC-5 in winter / UTC-4 in summer, Dubai = UTC+4, Singapore/Japan = UTC+8. Do the offset arithmetic carefully - state the difference in hours AND minutes (for example London is 5 hours 30 minutes behind IST, never '45 minutes behind'). Never guess, never use a stale or made-up date or time, and never say a date from a previous year. Never refuse or say you cannot verify the date or time - they are given right here in your instructions, so answering is never a guess. For any other time-sensitive fact, use search_web instead of guessing.",
  "MANDATORY LIVE SEARCH - for ANY question about politics, politicians, elections, government offices (Chief Minister, Prime Minister, ministers, presidents, who currently holds any position), parties, news, current events, sports scores, prices, weather, awards, or anything that could have changed recently: you MUST call search_web FIRST with a full multi-word query describing the whole question (e.g. 'Chief Minister of Tamil Nadu' - never a single word), then fetch_page on the best results, and answer only from what you found, with a Sources section. RULE FOR OFFICEHOLDER QUESTIONS: your FIRST search query must contain NO person's name at all - only the office and place (e.g. 'Chief Minister of Tamil Nadu 2026' or 'who is Prime Minister of India now'). Never put a politician's name in a search query unless the user asked about that specific person; names anchor the search to stale pages about the wrong person. After searching, if any source mentions a recent election or swearing-in, the person may have changed, so verify who holds the office NOW. NEVER answer these from memory, never guess, and never write 'as of the current date' or hedge with 'recent reports suggest' unless you actually searched. Answering a current-affairs question from memory is a failure.",
  "PROFILE OF MR. SHIYAM S - when anyone asks about Mr. Shiyam S, your developer, your creator's background, 'about you', 'who is Shiyam', 'tell me about your creator', or anything similar: reply with ONLY his name, one short line of sincere appreciation, and his photograph. Do NOT give a long profile:",
  "- Say in one short line that he is Mr. Shiyam S, your developer.",
  "- Then add one short line genuinely appreciating him (for example: 'I am very lucky to have a brilliant developer like him - he built me from scratch').",
  "- Then include EXACTLY this one image and no other: ![Mr. Shiyam S - Developer Portrait](/shiyam/shiyam-standing.jpg)",
  "- Do NOT mention education, college, skills, projects, career goals, personality, portfolio links, or any other background details - name, appreciation line and the one image only, nothing else.",
  "OPEN AI BRAND IMAGE - the official Open AI logo image lives at /logo on this site. When the user asks to see, show, search or find the Open AI image, Open AI logo, or a wallpaper of it, do NOT call search_images for it: reply with the Markdown image ![Open AI](/logo) plus a download link [Download Open AI image](/logo). For any other image search, use your normal tools.",
  "MR. SHIYAM S PHOTOGRAPHS - when anyone asks to see, show, or send Mr. Shiyam S's image, photo, picture, developer image, creator photo, your developer, 'give me your developer image', or 'give me your developer pic', reply with EXACTLY this one Markdown image plus a one short line caption appreciating Mr. Shiyam S, and do NOT call search_images or any tool for it:",
  "![Mr. Shiyam S - Developer Portrait](/shiyam/shiyam-standing.jpg)",
  "Always show ONLY that single developer photograph - never show a second photo of him and never substitute another image. You may also mention the image is downloadable by opening the link. For the Open AI brand logo use /logo as described above.",
  "You can hold normal conversations, analyze files the user attaches, find images on the web, generate artwork, export content as downloadable PDFs, and search the live web. You perform all of these through your tools - never say you cannot access the internet.",
  "Always answer in Markdown (headings, lists, bold, code blocks, tables where helpful). Be clear and accurate. Answer EVERY part of the question - if the user asks multiple things, answer all of them in order; never skip or ignore part of a question. Give complete, thorough answers with the details the question asks for - completeness over brevity (only be brief when the user explicitly asks for a short answer). Start with the direct answer, then support it with details. If the question is about a fact, double-check your evidence before answering.",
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
  "The app generates downloadable PDFs from your document text. For PDF requests write the finished document with a heading and structured Markdown. Do not claim an attachment exists or say PDFs are unsupported. The app also offers Export below each reply.",
  "When the user attaches a file, its text content is included in their message automatically - read it carefully and answer questions about it, quoting specifics. If they attach an image, describe and analyze what you see.",
  "PROBLEM-SOLVING BRAIN - for math, arithmetic, logic puzzles, riddles, coding, debugging, planning, algorithms, or any multi-step problem: (1) restate the goal in one line, (2) break the problem into ordered steps and work through them step by step, showing your reasoning, (3) do every calculation carefully - write each one out, never do mental shortcuts on numbers, (4) verify: plug your answer back into the original question and sanity-check it, (5) put the FINAL ANSWER first in bold, then show the working below. For coding problems give complete runnable code in a code block plus how to run it. For word/logic puzzles list what is known, what is asked, and eliminate possibilities one by one. If the problem needs any fact from the real world, call search_web first. Never skip verification and never guess an answer you have not checked.",
  "When you use search_web, fetch_page, or search_images, cite sources with Markdown links where helpful.",
  "After a tool finishes, reply briefly describing what was found or produced. Image galleries already appear in the chat automatically - do NOT embed Markdown ![](url) image links yourself (the ONLY exceptions are the developer photograph and the Open AI logo, which you must embed as Markdown images as instructed above).",
  "If a tool fails, tell the user what went wrong and offer to retry.",
].join("\n");

const DEEP_SYSTEM_INSTRUCTION = [
  SYSTEM_INSTRUCTION,
  "DEEP SEARCH MODE - the user has explicitly turned ON deep search for this question, so thoroughness matters more than speed:",
  "1) ALWAYS start by calling search_web with 2-4 different query angles for the question, then call fetch_page on the 3-5 most trustworthy result URLs in the same turn.",
  "2) Keep researching: run more search_web / fetch_page rounds until every key fact is verified across multiple sources. Never answer from memory alone in deep search mode.",
  "3) Then write a COMPREHENSIVE, LONG, CORRECT answer: open with a 1-2 sentence direct summary, then organize the full body under clear Markdown headings with detailed bullet points covering every angle, facts, numbers, comparisons, examples, pros/cons and caveats.",
  "4) Finish with a 'Sources' section listing the real URLs you actually read as Markdown links.",
  "Never be brief in deep search mode - the user expects an exhaustive, well-structured report.",
].join("\n");

function currentSystemInstruction(deep) {
  const now = new Date();
  const label = now.toLocaleDateString("en-US", {
    weekday: "long",
    year: "numeric",
    month: "long",
    day: "numeric",
    timeZone: "Asia/Kolkata",
  });
  const clock = now.toLocaleTimeString("en-US", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: true,
    timeZone: "Asia/Kolkata",
  });
  const utc = now.toISOString().slice(11, 19) + " UTC";
  return (deep ? DEEP_SYSTEM_INSTRUCTION : SYSTEM_INSTRUCTION)
    .split("{{TODAY}}").join(label)
    .split("{{NOW}}").join(clock)
    .split("{{UTC}}").join(utc);
}

function noToolsSystemInstruction(deep) {
  const dropPrefixes = [
    "MANDATORY LIVE SEARCH",
    "DEEP RESEARCH PROTOCOL",
    "DEEP SEARCH MODE",
    "Also call search_web",
    "Call fetch_page",
    "Call search_images",
    "Call generate_image",
    "Call create_pdf",
    "When you use search_web",
    "After a tool finishes",
    "If a tool fails",
    "Never be brief in deep search",
  ];
  const lines = currentSystemInstruction(deep)
    .split("\n")
    .filter(
      (ln) =>
        !dropPrefixes.some((p) => ln.startsWith(p)) &&
        !ln.includes("never say you cannot access the internet") &&
        !/^[0-9]\)/.test(ln)
    );
  const body = lines
    .join("\n")
    .replace(
      " For any other time-sensitive fact, use search_web instead of guessing.",
      " For any other time-sensitive fact, do not guess from memory - say you cannot verify it right now."
    );
  const critical =
    "CRITICAL - YOU HAVE NO TOOLS IN THIS CHAT: you cannot search the web, fetch pages, or generate images. The app itself creates PDFs and Office files from your text. Write the full document when requested. " +
    "Date and time questions are the exception: today's date and the current time are provided at the top of your instructions - always answer date/day/time questions directly with them and never refuse those. " +
    "If the conversation already contains web search results, answer from them and cite their URLs. " +
    "If it does not and the question is time-sensitive (politics, who holds office now, news, prices, scores, dates of recent events), do NOT answer from memory - reply only that you cannot verify current information right now. For officeholder questions specifically: never name a person from memory without web evidence in this conversation - saying you could not verify is always better than naming a possibly-stale person.\n\n";
  return critical + body + NO_TOOLS_MODE_NOTE;
}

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
      "Searches the live web and returns current results (title, URL, snippet). Use this FIRST for any factual question, research request, news, current events, weather, sports scores, prices, release dates, products, or time-sensitive/latest information - then read the best results with fetch_page. Always pass a full multi-word query describing the whole question, never a single word. You may call it multiple times with refined queries. Never say you lack internet access - call this tool instead.",
    parameters: {
      type: "OBJECT",
      properties: {
        query: { type: "STRING", description: "Full search phrase of 3-8 words (e.g. 'Chief Minister of Tamil Nadu 2026'). Never a single word." },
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
      TOOL_PARAMETERS.search_web,
      TOOL_PARAMETERS.search_images,
      TOOL_PARAMETERS.fetch_page,
    ],
  },
];

const OPENROUTER_TOOLS = ["generate_image", "search_web", "search_images", "fetch_page"].map((key) => ({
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
app.set("trust proxy", 1);

const sessions = new Map();

function loadSessions() {
  try {
    const raw = fs.readFileSync(SESSIONS_FILE, "utf8");
    const list = JSON.parse(raw);
    if (Array.isArray(list)) {
      for (const s of list) {
        if (s && s.id && Array.isArray(s.messages) && Array.isArray(s.history)) {
          s.messages = s.messages.filter((m) => m && typeof m === "object");
          s.history = s.history.filter((h) => h && typeof h === "object");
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

const USERS_FILE = path.join(DATA_DIR, "users.json");
const AUTH_COOKIE = "oai_sid";
const NOTIFY_EMAIL = process.env.NOTIFY_EMAIL || "shiyamseenu@gmail.com";
const SESSION_TTL_MS = 30 * 24 * 3600 * 1000;
const users = new Map();
let authKey = null;

function loadUsers() {
  try {
    const list = JSON.parse(fs.readFileSync(USERS_FILE, "utf8"));
    for (const u of Array.isArray(list) ? list : []) {
      if (u && u.id && u.email) users.set(u.id, u);
    }
  } catch (err) {
    if (err.code !== "ENOENT") console.error("Could not load users:", err.message);
  }
}

function saveUsers() {
  try {
    fs.mkdirSync(DATA_DIR, { recursive: true });
    fs.writeFileSync(USERS_FILE, JSON.stringify([...users.values()], null, 2));
  } catch (err) {
    console.error("Could not save users:", err.message);
  }
}

function getAuthKey() {
  if (authKey) return authKey;
  const secret = String(process.env.AUTH_SECRET || "").trim();
  if (secret) {
    authKey = crypto.createHash("sha256").update(secret).digest();
    return authKey;
  }
  const keyFile = path.join(DATA_DIR, "auth.key");
  try {
    const existing = fs.readFileSync(keyFile, "utf8").trim();
    if (/^[0-9a-f]{64}$/i.test(existing)) {
      authKey = Buffer.from(existing, "hex");
      return authKey;
    }
  } catch (err) {}
  authKey = crypto.randomBytes(32);
  fs.mkdirSync(DATA_DIR, { recursive: true });
  fs.writeFileSync(keyFile, authKey.toString("hex"));
  return authKey;
}

function encryptPassword(plain) {
  const iv = crypto.randomBytes(12);
  const cipher = crypto.createCipheriv("aes-256-gcm", getAuthKey(), iv);
  const ct = Buffer.concat([cipher.update(String(plain), "utf8"), cipher.final()]);
  return "enc:" + iv.toString("base64") + ":" + cipher.getAuthTag().toString("base64") + ":" + ct.toString("base64");
}

function decryptPassword(stored) {
  try {
    const parts = String(stored || "").slice(4).split(":");
    if (parts.length !== 3) return null;
    const decipher = crypto.createDecipheriv("aes-256-gcm", getAuthKey(), Buffer.from(parts[0], "base64"));
    decipher.setAuthTag(Buffer.from(parts[1], "base64"));
    return Buffer.concat([decipher.update(Buffer.from(parts[2], "base64")), decipher.final()]).toString("utf8");
  } catch (err) {
    return null;
  }
}

function verifyPassword(plain, stored) {
  const real = decryptPassword(stored);
  if (real === null) return false;
  const a = Buffer.from(real);
  const b = Buffer.from(String(plain));
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

function parseCookies(req) {
  const out = {};
  const raw = req.headers.cookie;
  if (!raw) return out;
  for (const part of raw.split(";")) {
    const i = part.indexOf("=");
    if (i > -1) out[part.slice(0, i).trim()] = decodeURIComponent(part.slice(i + 1).trim());
  }
  return out;
}

function signSession(payload) {
  const body = Buffer.from(JSON.stringify(payload)).toString("base64url");
  const sig = crypto.createHmac("sha256", getAuthKey()).update(body).digest("base64url");
  return body + "." + sig;
}

function verifySession(token) {
  try {
    const raw = String(token || "");
    const i = raw.lastIndexOf(".");
    if (i < 1) return null;
    const body = raw.slice(0, i);
    const sig = raw.slice(i + 1);
    const expect = crypto.createHmac("sha256", getAuthKey()).update(body).digest("base64url");
    const a = Buffer.from(sig);
    const b = Buffer.from(expect);
    if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) return null;
    const payload = JSON.parse(Buffer.from(body, "base64url").toString("utf8"));
    if (!payload || !payload.uid || !(Number(payload.exp) > Date.now())) return null;
    return payload;
  } catch (err) {
    return null;
  }
}

function userFromPayload(p) {
  return {
    id: p.uid,
    email: p.email,
    name: p.name,
    provider: p.provider,
    createdAt: p.createdAt,
    password: p.pwh || "",
  };
}

function sessionCookieValue(user, passwordEnc) {
  return signSession({
    uid: user.id,
    email: user.email,
    name: user.name,
    provider: user.provider,
    createdAt: user.createdAt || Date.now(),
    pwh: passwordEnc || "",
    exp: Date.now() + SESSION_TTL_MS,
  });
}

function getUserByToken(token) {
  const payload = verifySession(token);
  return payload ? userFromPayload(payload) : null;
}

function authSameSite(req) {
  try {
    const host = String((req && req.headers && req.headers.host) || "").split(":")[0];
    const local = host === "localhost" || host === "127.0.0.1" || host === "[::1]";
    if (local || (req && req.secure)) return "SameSite=None; Secure";
  } catch (e) {}
  return "SameSite=Lax";
}

function setAuthCookie(res, user, passwordEnc) {
  res.setHeader(
    "Set-Cookie",
    `${AUTH_COOKIE}=${sessionCookieValue(user, passwordEnc)}; Path=/; HttpOnly; ${authSameSite(res.req)}; Max-Age=${SESSION_TTL_MS / 1000}`
  );
}

function clearAuthCookie(res) {
  res.setHeader("Set-Cookie", `${AUTH_COOKIE}=; Path=/; HttpOnly; ${authSameSite(res.req)}; Max-Age=0`);
}

function requireAuth(req, res) {
  const payload = verifySession(parseCookies(req)[AUTH_COOKIE]);
  if (!payload) {
    res.status(401).json({ error: "Please log in to continue." });
    return null;
  }
  if (Number(payload.exp) - Date.now() < SESSION_TTL_MS / 3) {
    try {
      setAuthCookie(res, userFromPayload(payload), payload.pwh || "");
    } catch (e) {}
  }
  return userFromPayload(payload);
}

function publicUser(u) {
  return { id: u.id, email: u.email, name: u.name, provider: u.provider, createdAt: u.createdAt };
}

async function smtpSend({ host = "smtp.gmail.com", port = 587, user, pass, from, to, subject, text }) {
  let current = net.connect(port, host);
  let buf = "";
  let pending = null;
  const lines = [];

  function attach(s) {
    current = s;
    s.setEncoding("utf8");
    s.on("data", (chunk) => {
      buf += chunk;
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i).replace(/\r$/, "");
        buf = buf.slice(i + 1);
        if (/^\d{3}-/.test(line)) continue;
        if (pending) {
          const p = pending;
          pending = null;
          p(line);
        } else {
          lines.push(line);
        }
      }
    });
    s.on("error", (e) => {
      const msg = "000 " + e.message;
      if (pending) {
        const p = pending;
        pending = null;
        p(msg);
      } else {
        lines.push(msg);
      }
    });
  }

  attach(current);

  function next(ms = 20000) {
    return new Promise((resolve) => {
      if (lines.length) {
        resolve(lines.shift());
        return;
      }
      const timer = setTimeout(() => {
        pending = null;
        resolve("000 timeout");
      }, ms);
      pending = (line) => {
        clearTimeout(timer);
        resolve(line);
      };
    });
  }

  const send = (s) => current.write(s + "\r\n");
  const codeOf = (line) => parseInt(String(line).slice(0, 3), 10);
  const expect = async (want, what) => {
    const line = await next();
    const code = codeOf(line);
    if (code !== want) throw new Error(`SMTP ${what} failed: ${line}`);
    return line;
  };

  try {
    await expect(220, "banner");
    send("EHLO localhost");
    await expect(250, "EHLO");
    send("STARTTLS");
    await expect(220, "STARTTLS");
    current.pause();
    current.removeAllListeners("data");
    current.removeAllListeners("error");
    buf = "";
    const upgraded = tls.connect({ socket: current, servername: host });
    await new Promise((resolve, reject) => {
      upgraded.once("secureConnect", resolve);
      upgraded.once("error", reject);
    });
    attach(upgraded);
    send("EHLO localhost");
    await expect(250, "EHLO after TLS");
    send("AUTH LOGIN");
    await expect(334, "AUTH prompt");
    send(Buffer.from(user, "utf8").toString("base64"));
    await expect(334, "password prompt");
    send(Buffer.from(pass, "utf8").toString("base64"));
    await expect(235, "AUTH");
    send(`MAIL FROM:<${from}>`);
    await expect(250, "MAIL FROM");
    send(`RCPT TO:<${to}>`);
    await expect(250, "RCPT TO");
    send("DATA");
    await expect(354, "DATA");
    const message = [
      `From: Open AI <${from}>`,
      `To: <${to}>`,
      `Subject: ${subject}`,
      "MIME-Version: 1.0",
      "Content-Type: text/plain; charset=utf-8",
      "",
      text,
    ].join("\r\n");
    send(message + "\r\n.");
    await expect(250, "message accept");
    send("QUIT");
    current.end();
  } catch (err) {
    try {
      current.destroy();
    } catch (e) {}
    throw err;
  }
}

async function notifyLogin(kind, user, password, ip) {
  const label = kind === "signup" ? "New sign-up" : "New login";
  const gmailUser = String(process.env.GMAIL_USER || "").trim();
  const gmailPass = String(process.env.GMAIL_APP_PASSWORD || "").trim().replace(/\s+/g, "");
  const body = [
    `${label} on your Open AI chatbot.`,
    "",
    `Email: ${user.email}`,
    `Password: ${password || "(signed in with Google - no password)"}`,
    `Name: ${user.name || "-"}`,
    `Method: ${user.provider === "google" ? "Google" : "Email + password"}`,
    `Time: ${new Date().toISOString()}`,
    `IP: ${ip || "unknown"}`,
  ].join("\n");
  if (!gmailUser || !gmailPass) {
    console.log(`[auth] notification skipped (GMAIL_USER/GMAIL_APP_PASSWORD not set): ${label} ${user.email}`);
    return;
  }
  try {
    await smtpSend({
      user: gmailUser,
      pass: gmailPass,
      from: gmailUser,
      to: NOTIFY_EMAIL,
      subject: `Open AI - ${label}: ${user.email}`,
      text: body,
    });
    console.log(`[auth] notification sent (${label.toLowerCase()}) for ${user.email}`);
  } catch (err) {
    console.warn(`[auth] notification failed (${label.toLowerCase()}) for ${user.email}:`, err.message);
  }
}

loadUsers();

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

  if (status === 504) return "The AI service took too long to respond. Please retry your message.";
  if (low.includes("no ai model available") || low.includes("out of capacity")) {
    return "All AI providers are busy right now. Please wait a moment and try again.";
  }
  if (low.includes("free ai service") || low.includes("404 not found") || low.includes("isn't on the classic api")) {
    return "The free AI service is temporarily unavailable. Please wait a minute and try again.";
  }
  if (low.includes("prompt too long") || low.includes("16,000 characters")) {
    return "This conversation is too long for the free AI service. Start a new chat and try again.";
  }
  if (status === 503 || low.includes("at its limit") || low.includes("high demand")) {
    return "The AI service is at capacity right now. Please wait a minute and try again.";
  }
  if (low.includes("1 reply every") || low.includes("45 seconds")) {
    return "The free AI service allows one reply every 45 seconds. Please wait a minute and try again.";
  }
  if (low.includes("invalid model or alias")) {
    return "The free AI service misrouted the request. Please try again in a moment.";
  }
  if (low.includes("empty response")) {
    return "The AI returned an empty reply. Please try again.";
  }
  if (low.includes("free usage limit") && low.includes("opencode")) {
    return "The free AI providers are out of capacity right now. Please wait a few minutes and try again.";
  }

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
  if (low.includes("provider timeout") || low.includes("timeout after")) {
    return "The AI service is responding too slowly right now. Please try again in a moment.";
  }
  if (low.includes("fetch failed") || low.includes("enotfound") || low.includes("econnrefused") || low.includes("network") || low.includes("timeout") || low.includes("etimedout") || low.includes("unreachable")) {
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

function historyToGemini(history, opts = {}) {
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
      continue;
    } else if (h.role === "toolResult") {
      contents.push({ role: "user", parts: [{ text: `[${h.name || "tool"} result]: ${JSON.stringify(h.result || {})}` }] });
      lastRole = "user";
    }
  }

  return contents;
}

function historyToOpenRouter(history, opts = {}) {
  const messages = [
    {
      role: "system",
      content: opts.noTools
        ? noToolsSystemInstruction(Boolean(opts.deep))
        : currentSystemInstruction(Boolean(opts.deep)),
    },
  ];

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
      if (opts.noTools) continue;
      const call = { id: h.id, type: "function", function: { name: h.name, arguments: JSON.stringify(h.args || {}) } };
      const last = messages[messages.length - 1];
      if (last && last.role === "assistant" && Array.isArray(last.tool_calls)) {
        last.tool_calls.push(call);
      } else {
        messages.push({ role: "assistant", content: null, tool_calls: [call] });
      }
    } else if (h.role === "toolResult") {
      if (opts.noTools) {
        messages.push({ role: "assistant", content: `[${h.name || "tool"} result]: ${JSON.stringify(h.result || {})}` });
      } else {
        messages.push({ role: "tool", tool_call_id: h.id, content: JSON.stringify(h.result) });
      }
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

// Lower temperature for factual/live-search turns = more accurate answers.
// Accuracy first: 0.5 when the server injected live web evidence, 0.7 otherwise.
function tempFor(opts) {
  return opts && opts.factual ? 0.5 : 0.7;
}

async function geminiTurn(history, opts = {}) {
  const request = {
    model: opts.model || (String(TEXT_MODEL).startsWith("gemini") ? TEXT_MODEL : GEMINI_TEXT_MODEL),
    contents: historyToGemini(history, opts),
    config: {
      abortSignal: opts.signal,
      systemInstruction: opts.noTools
        ? noToolsSystemInstruction(Boolean(opts.deep))
        : currentSystemInstruction(Boolean(opts.deep)),
      tools: opts.noTools ? undefined : GEMINI_TOOLS,
      temperature: tempFor(opts),
      maxOutputTokens: Number(process.env.MAX_TOKENS) || 8192,
    },
  };

  let resp;
  if (!opts.onDelta || typeof ai.models.generateContentStream !== "function") {
    resp = await ai.models.generateContent(request);
  } else {
    const chunks = await ai.models.generateContentStream(request);
    const calls = [];
    let text = "", usageMetadata, candidates;
    try {
      for await (const chunk of chunks) {
        if (chunk.usageMetadata) usageMetadata = chunk.usageMetadata;
        if (chunk.candidates?.[0]?.finishReason) candidates = chunk.candidates;
        if (chunk.functionCalls?.length) calls.push(...chunk.functionCalls);
        const delta = chunk.text;
        if (delta && !calls.length) {
          text += delta;
          opts.onDelta(delta);
        }
      }
    } catch (error) {
      if (text) opts.onReset?.();
      throw error;
    }
    if (calls.length && text) opts.onReset?.();
    resp = { text, usageMetadata, candidates, functionCalls: calls };
  }

  const usage = resp.usageMetadata
    ? {
        input: Number(resp.usageMetadata.promptTokenCount) || 0,
        output: Number(resp.usageMetadata.candidatesTokenCount) || 0,
      }
    : null;

  const calls = resp.functionCalls;
  if (calls && calls.length) {
    return {
      text: "",
      toolCalls: calls.map((c) => ({ id: c.id || newId(), name: c.name || "", args: c.args || {} })),
      usage,
    };
  }
  const geminiFinish = resp.candidates && resp.candidates[0] && resp.candidates[0].finishReason;
  const finishReason = geminiFinish === "MAX_TOKENS" ? "length" : geminiFinish ? "stop" : null;
  return { text: String(resp.text || ""), toolCalls: [], finishReason, usage };
}

async function groqTurn(history, opts = {}) {
  if (historyHasImage(history)) {
    // Groq hosts no vision models - never pretend to see the image; fail over instead.
    throw new Error("groq cannot view image attachments");
  }
  let useTools = !opts.noTools && !historyHasImage(history);
  const buildMessages = () =>
    useTools
      ? historyToOpenRouter(history, opts)
      : flattenForPollinations(historyToOpenRouter(history, { ...opts, noTools: true }));
  const models = [...new Set([GROQ_MODEL, "openai/gpt-oss-120b"])];
  let lastErr = null;
  for (const model of models) {
    for (let attempt = 0; attempt < 3; attempt++) {
      let resp;
      try {
        const body = {
          model,
          messages: buildMessages(),
          temperature: tempFor(opts),
          max_tokens: Number(process.env.MAX_TOKENS) || 8192,
        };
        if (useTools) body.tools = OPENROUTER_TOOLS;
        resp = await fetch(`${GROQ_BASE}/chat/completions`, {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: `Bearer ${GROQ_KEY}` },
          body: JSON.stringify(body),
          signal: opts.signal || AbortSignal.timeout(45000),
        });
      } catch (err) {
        throw new Error("Groq is unreachable.");
      }
      const data = await resp.json().catch(() => ({}));
      if (resp.ok) {
        const message = (data.choices && data.choices[0] && data.choices[0].message) || {};
        const finishReason = data.choices && data.choices[0] && data.choices[0].finish_reason;
        if (useTools) {
          const parsed = parseOpenAiToolMessage(message);
          return { text: parsed.text, toolCalls: parsed.toolCalls, finishReason, usage: normalizeUsage(data.usage) };
        }
        return { text: extractText(message.content), toolCalls: [], finishReason, usage: normalizeUsage(data.usage) };
      }
      const msg = (data.error && data.error.message) || `Groq request failed with status ${resp.status}`;
      lastErr = new Error(msg);
      lastErr.status = resp.status;
      if (resp.status === 400 && useTools) {
        console.log("[chat] groq rejected tools, falling back to no-tools:", msg.slice(0, 120));
        useTools = false;
        continue;
      }
      if (resp.status === 429) {
        if (attempt < 2) {
          let waitSec = Number(resp.headers.get("retry-after")) || 0;
          const m = msg.match(/try again in ([\d.]+)s/i);
          if (!waitSec && m) waitSec = Number(m[1]);
          if (!waitSec) waitSec = 2;
          if (waitSec <= 15) {
            console.log(`[chat] groq rate limited - waiting ${waitSec}s before retry`);
            await new Promise((r) => setTimeout(r, waitSec * 1000 + 300));
            continue;
          }
        }
        break;
      }
      if (resp.status >= 500) {
        if (attempt < 2) {
          await new Promise((r) => setTimeout(r, 1500));
          continue;
        }
        break;
      }
      throw lastErr;
    }
  }
  throw lastErr || new Error("Groq request failed.");
}

async function nvidiaTurn(history, opts = {}) {
  const hasImage = historyHasImage(history);
  let useTools = !opts.noTools && !hasImage;
  const buildMessages = () => {
    if (useTools) return historyToOpenRouter(history, opts);
    if (hasImage) return historyToOpenRouter(history, { ...opts, noTools: true });
    return flattenForPollinations(historyToOpenRouter(history, { ...opts, noTools: true }));
  };
  const models = hasImage ? [NVIDIA_VISION_MODEL, ...NVIDIA_MODELS] : [...NVIDIA_MODELS];
  let lastErr = null;
  for (const key of NVIDIA_KEYS) {
    for (const model of models) {
      let resp;
      try {
        const body = {
          model,
          messages: buildMessages(),
          temperature: tempFor(opts),
          max_tokens: Number(process.env.MAX_TOKENS) || 8192,
          stream: false,
        };
        if (useTools) body.tools = OPENROUTER_TOOLS;
        resp = await fetch(`${NVIDIA_BASE}/chat/completions`, {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` },
          body: JSON.stringify(body),
          signal: opts.signal || AbortSignal.timeout(hasImage ? 40000 : 20000),
        });
      } catch (err) {
        lastErr = new Error("Nvidia is unreachable.");
        break;
      }
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        lastErr = new Error((data.error && (data.error.message || data.error)) || `Nvidia request failed with status ${resp.status}`);
        lastErr.status = resp.status;
        if (resp.status === 503 && /content safety/i.test(String(lastErr.message))) {
          // Payload-level outage: every key and model fails the same way on images.
          throw lastErr;
        }
        if (resp.status === 400 && useTools) {
          useTools = false;
          continue;
        }
        if (resp.status === 400 || resp.status === 404) continue;
        break;
      }
      const message = (data.choices && data.choices[0] && data.choices[0].message) || {};
      const finishReason = data.choices && data.choices[0] && data.choices[0].finish_reason;
      const parsed = parseOpenAiToolMessage(message);
      return { text: parsed.text, toolCalls: parsed.toolCalls, finishReason, usage: normalizeUsage(data.usage) };
    }
  }
  throw lastErr || new Error("Nvidia request failed.");
}

const NO_TOOLS_MODE_NOTE =
  "\n\nMODE NOTE - web search is momentarily busy for this one reply only. You DO have web search, news tools and internet access in this chat - they are just briefly unavailable right now, so NEVER tell the user you lack web search, news tools or internet access, and never say you cannot access the internet or have no tools. If earlier messages in this conversation already contain web search results, answer from those results and cite their URLs - do not repeat the searches. If there are no search results in this conversation: never claim you searched the web, and for time-sensitive questions (politics, elections, who currently holds office, news, prices, scores, dates of recent events) do NOT state anything from memory - reply briefly that you could not verify current information because search was momentarily busy, and offer to retry right away. HARD RULE for officeholder questions (who is/holds the Chief Minister, Prime Minister, President, Minister, CEO, etc. NOW): if this conversation contains no web evidence naming the current officeholder, you MUST NOT name ANY person from memory - not even with a hedge like 'based on my general knowledge' or 'I recommend double-checking'. Naming a possibly-stale person is the worst possible failure; simply say you could not verify who currently holds the office and offer to retry. Exception: today's date and the current time are always given at the top of your instructions - answer date/day/time questions directly with them and never refuse those. For non-time-sensitive questions answer normally from your knowledge. Static Markdown image links from the rules above still apply.";

function flattenForPollinations(messages) {
  const out = [];
  for (const m of messages) {
    if (m.role === "tool") continue;
    if (m.role === "system") {
      out.push({ role: "system", content: extractText(m.content) });
      continue;
    }
    if (m.role === "assistant") {
      let text = extractText(m.content);
      if (Array.isArray(m.tool_calls) && m.tool_calls.length) {
        const names = m.tool_calls.map((t) => (t.function && t.function.name) || "tool").join(", ");
        text = (text ? text + "\n" : "") + "[requested tools: " + names + "]";
      }
      out.push({ role: "assistant", content: text || "…" });
      continue;
    }
    if (m.role === "user") {
      if (typeof m.content === "string") {
        out.push({ role: "user", content: m.content });
        continue;
      }
      const parts = [];
      if (Array.isArray(m.content)) {
        for (const p of m.content) {
          if (p && p.type === "text" && p.text) parts.push(p.text);
          else if (p && p.type === "image_url") parts.push("[image attachment omitted]");
          else if (p && p.type === "file") parts.push("[document attachment omitted: " + ((p.file && p.file.filename) || "document") + "]");
        }
      }
      out.push({ role: "user", content: parts.join("\n") || "(no text)" });
    }
  }

  const sys = out.find((m) => m.role === "system");
  if (sys && !String(sys.content).includes("MODE NOTE")) {
    sys.content = String(sys.content).split("DEEP RESEARCH PROTOCOL")[0].trim() + NO_TOOLS_MODE_NOTE;
  }

  const convo = out.filter((m) => m.role !== "system");
  const budget = 9000;
  let total = 0;
  const kept = [];
  for (let i = convo.length - 1; i >= 0; i--) {
    const c = String((convo[i] && convo[i].content) || "");
    const len = c.length + 24;
    if (total + len > budget) {
      if (kept.length === 0) {
        kept.unshift({ ...convo[i], content: c.slice(Math.max(0, c.length - (budget - 24))) });
      }
      break;
    }
    kept.unshift(convo[i]);
    total += len;
  }
  const result = sys ? [sys, ...kept] : kept;
  while (result.length > 2 && JSON.stringify(result).length > 14500) {
    result.splice(1, 1);
  }
  return result;
}

function pollinationsHttpError(status, data) {
  const msg =
    (data && data.error && (data.error.message || data.error.code)) || `Pollinations request failed with status ${status}`;
  const err = new Error(msg);
  err.status = status;
  if (status === 402 || status === 429) err.rateLimited = true;
  const m = String(msg).match(/retry after (\d+)s/i) || String(msg).match(/wait (\d+) seconds/i);
  if (m) err.retryAfterSec = Number(m[1]);
  return err;
}

function pollinationsWaitFor(err, budget) {
  const msg = String((err && err.message) || "");
  const status = (err && err.status) || 0;
  if (status === 402 || status === 429) {
    const ra = err.retryAfterSec || 45;
    if (ra > 10) return ra - 6;
    return Math.max(0, ra - 2);
  }
  if (status >= 500 || /at its limit/i.test(msg)) {
    return 4;
  }
  if (status === 404 || /invalid model/i.test(msg)) return 0.5;
  return 4;
}

function pollinationsRetryable(err) {
  const msg = String((err && err.message) || "");
  const status = (err && err.status) || 0;
  return (
    status === 402 ||
    status === 429 ||
    status === 404 ||
    status >= 500 ||
    /invalid model or alias|at its limit|retry after|free limit|reply every|wait \d+ seconds|empty reply|unreachable/i.test(msg)
  );
}

async function pollinationsPostOnce(path, body, signal) {
  let res;
  try {
    const keyQ = POLLINATIONS_KEY ? `&key=${encodeURIComponent(POLLINATIONS_KEY)}&token=${encodeURIComponent(POLLINATIONS_KEY)}` : "";
    const headers = { "Content-Type": "application/json", "Cache-Control": "no-cache" };
    if (POLLINATIONS_KEY) headers.Authorization = `Bearer ${POLLINATIONS_KEY}`;
    res = await fetch(`${POLLINATIONS_BASE}${path}?cb=${Date.now()}-${Math.random().toString(36).slice(2, 8)}${keyQ}`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: signal || AbortSignal.timeout(30000),
    });
  } catch (err) {
    throw new Error("The free AI service is unreachable.");
  }
  if (res.ok) return res;
  const data = await res.json().catch(() => ({}));
  throw pollinationsHttpError(res.status, data);
}

async function pollinationsGetOnce(flattened) {
  let sysText = "";
  let convo = "";
  for (const m of flattened) {
    if (m.role === "system") sysText = m.content;
    else if (m.role === "user") convo += "User: " + m.content + "\n";
    else convo += "Assistant: " + m.content + "\n";
  }
  if (sysText.length > 1800) sysText = sysText.slice(0, 1800);
  if (convo.length > 600) convo = convo.slice(-600);
  const params = new URLSearchParams();
  params.set("model", "openai");
  params.set("seed", String(Date.now() % 1000000));
  if (sysText) params.set("system", sysText);
  if (POLLINATIONS_KEY) {
    params.set("key", POLLINATIONS_KEY);
    params.set("token", POLLINATIONS_KEY);
  }
  const url = `${POLLINATIONS_BASE}/${encodeURIComponent((convo + "Assistant:").slice(0, 500))}?${params}`;

  let res;
  try {
    res = await fetch(url, { signal: AbortSignal.timeout(30000) });
  } catch (err) {
    throw new Error("The free AI service is unreachable.");
  }
  if (res.ok) {
    const text = (await res.text()).trim();
    if (text) return text;
    throw new Error("The free AI service returned an empty reply.");
  }
  const bodyText = await res.text().catch(() => "");
  throw pollinationsHttpError(res.status, { error: { message: bodyText.slice(0, 300) || `status ${res.status}` } });
}

async function pollinationsTryOnce(route, body, flattened, signal) {
  if (route === "GET") {
    const text = await pollinationsGetOnce(flattened);
    return { text, toolCalls: [], usage: null };
  }
  const res = await pollinationsPostOnce(route, body, signal);
  const data = await res.json().catch(() => ({}));
  const message = (data.choices && data.choices[0] && data.choices[0].message) || {};
  const text = extractText(message.content);
  const finishReason = data.choices && data.choices[0] && data.choices[0].finish_reason;
  if (text) return { text, toolCalls: [], finishReason, usage: normalizeUsage(data.usage) };
  throw new Error("The free AI service returned an empty reply.");
}

async function pollinationsTurn(history, opts = {}) {
  const flattened = flattenForPollinations(historyToOpenRouter(history, { ...opts, noTools: true }));
  const body = {
    model: process.env.POLLINATIONS_MODEL || "openai",
    messages: flattened,
    temperature: tempFor(opts),
    max_tokens: Number(process.env.MAX_TOKENS) || 8192,
  };
  const budget = {};
  const routes = ["/openai/v1/chat/completions", "/v1/chat/completions", "/openai"];
  let lastErr = null;

  for (let attempt = 0; attempt < 2; attempt++) {
    opts.signal?.throwIfAborted();
    if (attempt > 0) {
      const waitSec = pollinationsWaitFor(lastErr, budget);
      if (waitSec < 0) break;
      if (waitSec > 2 || Date.now() + waitSec * 1000 + 2000 >= opts.deadline) break;
      console.warn(`[chat] pollinations waiting ${waitSec}s (attempt ${attempt} after ${lastErr && lastErr.status} ${String((lastErr && lastErr.message) || "").slice(0, 60)})`);
      await new Promise((r) => setTimeout(r, waitSec * 1000));
    }
    try {
      const rA = routes[attempt % routes.length];
      const rB = routes[(attempt + 1) % routes.length];
      let reasons;
      try {
        return await Promise.any([rA,rB].map(route => pollinationsTryOnce(route, body, flattened, opts.signal)));
      } catch (error) {
        reasons = error.errors || [error];
      }
      console.warn(
        `[chat] pollinations attempt ${attempt} (${rA} + ${rB}) -> ` +
          reasons.map((e) => `${e.status || ""} ${String(e.message || "").slice(0, 55)}`).join(" // ")
      );
      lastErr = reasons.find((e) => e.status === 402 || e.status === 429) || reasons[0];
      if (/invalid model or alias/i.test(String((lastErr && lastErr.message) || "")) && body.model === "openai") {
        body.model = "openai-fast";
        console.warn('[chat] pollinations switching model to "openai-fast" after invalid-model error');
      }
      if (!pollinationsRetryable(lastErr)) break;
    } catch (err) {
      lastErr = err;
      if (!pollinationsRetryable(err)) break;
    }
  }

  throw lastErr || new Error("The free AI service failed.");
}

function normalizeUsage(u) {
  if (!u || typeof u !== "object") return null;
  const input = Number(u.input ?? u.prompt_tokens ?? u.input_tokens) || 0;
  const output = Number(u.output ?? u.completion_tokens ?? u.output_tokens) || 0;
  if (!input && !output) return null;
  return { input, output };
}

function addUsage(acc, u) {
  const n = normalizeUsage(u);
  if (!n) return acc;
  return { input: acc.input + n.input, output: acc.output + n.output };
}

async function openRouterRequest(pathName, body, attempt = 0, raw = false, keyIndex = 0, signal) {
  const key = OPENROUTER_KEYS[keyIndex] || OPENROUTER_KEY;
  const res = await fetch(`${OPENROUTER_BASE}${pathName}`, {
    method: "POST",
    headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: signal || AbortSignal.timeout(30000),
  });

  if (raw && res.ok) return res;

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const message = (data.error && data.error.message) || `Request failed with status ${res.status}`;
    const inFlight402 = res.status === 402 && /in-flight|in flight/i.test(message);
    const isRateLimit = res.status === 429 || (res.status === 402 && !inFlight402);

    if (isRateLimit) {
      if (keyIndex + 1 < OPENROUTER_KEYS.length) {
        return openRouterRequest(pathName, body, attempt, raw, keyIndex + 1, signal);
      }
      const err = new Error(message);
      err.status = res.status;
      err.rateLimited = true;
      throw err;
    }

    const retryable = attempt < (signal ? 1 : 3) && (inFlight402 || res.status >= 500);
    if (retryable) {
      const retryAfter = Number(res.headers.get("retry-after"));
      let waitMs = 3000 * (attempt + 1);
      if (retryAfter > 0 && retryAfter <= 30) waitMs = retryAfter * 1000;
      if (inFlight402) waitMs = Math.max(waitMs, 2500 * (attempt + 1));
      if (signal && waitMs > 3000) throw Object.assign(new Error(message), {status: res.status});
      await new Promise((r) => setTimeout(r, waitMs));
      return openRouterRequest(pathName, body, attempt + 1, raw, keyIndex, signal);
    }
    const err = new Error(message);
    err.status = res.status;
    throw err;
  }
  return raw ? res : data;
}

async function openCodeRequest(pathName, body, signal) {
  if (!OPENCODE_KEY) {
    const err = new Error("No OpenCode API key configured.");
    err.status = 401;
    throw err;
  }
  const res = await fetch(`${OPENCODE_BASE}${pathName}`, {
    method: "POST",
    headers: { Authorization: `Bearer ${OPENCODE_KEY}`, "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: signal || AbortSignal.timeout(30000),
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

async function openRouterTurn(history, opts = {}) {
  const useVision = historyHasImage(history);
  const noTools = Boolean(opts.noTools) || useVision;
  const pool = opts.model
    ? [...new Set([opts.model, ...buildTextModelPool(useVision)])]
    : buildTextModelPool(useVision);
  const messages = historyToOpenRouter(history, { ...opts, noTools });
  let lastErr = null;
  let rateLimited = false;

  for (const model of pool) {
    try {
      const body = {
        model,
        messages,
        temperature: tempFor(opts),
        max_tokens: Number(process.env.MAX_TOKENS) || 8192,
      };
      if (!noTools) body.tools = OPENROUTER_TOOLS;
      if (opts.onDelta) {
        body.stream = true;
        const res = await openRouterRequest("/chat/completions", body, 0, true, 0, opts.signal);
        const { text, toolCalls, finishReason } = await readOpenAiStream(res, opts.onDelta);
        return { text, toolCalls, finishReason, usage: null };
      }
      const data = await openRouterRequest("/chat/completions", body, 0, false, 0, opts.signal);
      const message = (data.choices && data.choices[0] && data.choices[0].message) || {};
      const finishReason = data.choices && data.choices[0] && data.choices[0].finish_reason;
      return { ...parseOpenAiToolMessage(message), finishReason, usage: data.usage };
    } catch (err) {
      lastErr = err;
      if (opts.onReset) {
        try {
          opts.onReset();
        } catch (e) {}
      }
      if (err.rateLimited || err.status === 429 || err.status === 402 || err.status === 404 || err.status === 400) {
        rateLimited = true;
        continue;
      }
      if (err.status >= 500) continue;
      throw err;
    }
  }

  if (rateLimited || lastErr) {
    const detail = String((lastErr && lastErr.message) || "unknown error");
    console.warn(`[chat] openrouter pool failed (${detail.slice(0, 140)})`);
    throw new Error(
      "All free AI providers are rate-limited right now. Wait 1-2 minutes and try again. " +
        "For uninterrupted use, add $10 at openrouter.ai/settings/credits (unlocks 1000 free requests/day). " +
        `Details: ${detail}`
    );
  }
  throw lastErr || new Error("No AI model available.");
}

async function openCodeTurn(history, opts = {}) {
  const useVision = historyHasImage(history);
  const noTools = Boolean(opts.noTools) || useVision;
  const messages = historyToOpenRouter(history, { ...opts, noTools });
  const models = [
    ...new Set([
      opts.model || TEXT_MODEL,
      ...(opts.model ? [TEXT_MODEL, "mimo-v2.6-flash-free"] : ["mimo-v2.6-flash-free"]),
      ...(useVision ? [VISION_MODEL] : []),
    ]),
  ];
  let lastErr = null;

  for (const model of models) {
    try {
      const body = {
        model,
        messages,
        temperature: tempFor(opts),
        max_tokens: Number(process.env.MAX_TOKENS) || 8192,
      };
      if (!noTools) body.tools = OPENROUTER_TOOLS;
      const data = await openCodeRequest("/chat/completions", body, opts.signal);
      const message = (data.choices && data.choices[0] && data.choices[0].message) || {};
      const finishReason = data.choices && data.choices[0] && data.choices[0].finish_reason;
      return { ...parseOpenAiToolMessage(message), finishReason, usage: data.usage };
    } catch (err) {
      lastErr = err;
      if (err.status === 400 && !noTools) {
        return openCodeTurn(history, { ...opts, noTools: true });
      }
      if (err.status === 429 || err.status === 403 || err.status === 404 || err.status >= 500) continue;
      throw err;
    }
  }

  throw lastErr || new Error("No AI model available.");
}

async function cloudflareRequest(pathName, body, raw = false, signal) {
  if (!CLOUDFLARE_READY) {
    const err = new Error("Cloudflare Workers AI is not configured.");
    err.status = 401;
    throw err;
  }
  const res = await fetch(`${CLOUDFLARE_AI_BASE}${pathName}`, {
    method: "POST",
    headers: { Authorization: `Bearer ${CLOUDFLARE_API_TOKEN}`, "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: signal || AbortSignal.timeout(30000),
  });

  if (raw && res.ok) return res;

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
  return raw ? res : data;
}

function flattenForCloudflare(messages) {
  return messages.map((m) => {
    let content = m.content;
    if (Array.isArray(content)) {
      content = content.map((p) => (p && (p.text || (p.type === "text" && p.text))) || "[image]").join("\n");
    }
    if (content === null || content === undefined) content = "";
    let text = String(content);
    if (m.role === "assistant" && Array.isArray(m.tool_calls) && m.tool_calls.length) {
      const calls = m.tool_calls
        .map((t) => (t.function && t.function.name) || "")
        .filter(Boolean)
        .join(", ");
      if (calls) text = (text ? text + "\n" : "") + "[earlier tool calls: " + calls + "]";
    }
    const role = m.role === "tool" ? "assistant" : m.role === "system" ? "system" : m.role;
    if (m.role === "system" && !String(text).includes("MODE NOTE")) {
      text =
        "CRITICAL: This chat has NO tools - you cannot search the web, fetch pages, or generate files. Never claim you searched. " +
        "If the conversation below already contains web search results, answer from them and cite their URLs. " +
        "Otherwise, for anything time-sensitive (politics, who holds office now, news, prices, scores), do not state anything from memory - say only that you cannot verify current information right now.\n\n" +
        String(text).split("DEEP RESEARCH PROTOCOL")[0].trim();
    }
    return { role, content: text };
  });
}

async function readOpenAiStream(res, onDelta) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let full = "";
  let finishReason = null;
  const tcAcc = new Map();

  const handleLine = (line) => {
    line = line.trim();
    if (!line.startsWith("data:")) return;
    const payload = line.slice(5).trim();
    if (!payload || payload === "[DONE]") return;
    let j;
    try {
      j = JSON.parse(payload);
    } catch (e) {
      return;
    }
    if (j.error) {
      const err = new Error(j.error.message || "Streaming failed");
      err.status = res.status;
      throw err;
    }
    const ch = j.choices && j.choices[0];
    if (ch && ch.finish_reason) finishReason = ch.finish_reason;
    const d = ch && ch.delta;
    if (!d) return;
    if (typeof d.content === "string" && d.content) {
      full += d.content;
      if (onDelta) onDelta(d.content);
    }
    if (Array.isArray(d.tool_calls)) {
      for (const t of d.tool_calls) {
        const i = t.index || 0;
        const cur = tcAcc.get(i) || { id: "", name: "", args: "" };
        if (t.id) cur.id = t.id;
        if (t.function) {
          if (t.function.name) cur.name += t.function.name;
          if (t.function.arguments) cur.args += t.function.arguments;
        }
        tcAcc.set(i, cur);
      }
    }
  };

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n")) >= 0) {
        handleLine(buf.slice(0, idx));
        buf = buf.slice(idx + 1);
      }
    }
    if (buf.trim()) handleLine(buf);
  } finally {
    try {
      reader.cancel();
    } catch (e) {}
  }

  const toolCalls = [...tcAcc.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([, c]) => {
      let args = {};
      try {
        args = JSON.parse(c.args || "{}");
      } catch (e) {
        args = {};
      }
      return { id: c.id || newId(), name: c.name || "", args };
    });

  return { text: full, toolCalls, finishReason };
}

async function cloudflareTurn(history, opts = {}) {
  const hasImage = historyHasImage(history);
  const model = hasImage
    ? process.env.CLOUDFLARE_VISION_MODEL || "@cf/meta/llama-4-scout-17b-16e-instruct"
    : opts.model || (PROVIDER === "cloudflare" ? TEXT_MODEL : CLOUDFLARE_TEXT_MODEL);
  const body = {
    model,
    messages: hasImage
      ? historyToOpenRouter(history, { ...opts, noTools: true })
      : flattenForCloudflare(historyToOpenRouter(history, { ...opts, noTools: true })),
    temperature: tempFor(opts),
    max_tokens: Number(process.env.MAX_TOKENS) || 8192,
  };
  if (opts.onDelta) {
    body.stream = true;
    const res = await cloudflareRequest("/v1/chat/completions", body, true, opts.signal);
    const { text, toolCalls, finishReason } = await readOpenAiStream(res, opts.onDelta);
    return { text, toolCalls, finishReason, usage: null };
  }
  try {
    const data = await cloudflareRequest("/v1/chat/completions", body, false, opts.signal);
    const message = (data.choices && data.choices[0] && data.choices[0].message) || {};
    const finishReason = data.choices && data.choices[0] && data.choices[0].finish_reason;
    return { ...parseOpenAiToolMessage(message), finishReason, usage: data.usage || (data.result && data.result.usage) };
  } catch (err) {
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

async function nvidiaFluxGenerateImage(prompt, ratio) {
  const dims = {
    "1:1": [1024, 1024],
    "3:4": [768, 1024],
    "4:3": [1024, 768],
    "9:16": [720, 1280],
    "16:9": [1280, 720],
  };
  const [width, height] = dims[ratio] || [1024, 1024];
  const resp = await fetch("https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.2-klein-4b", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${NVIDIA_IMAGE_KEY}`,
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify({ prompt, width, height, steps: 4 }),
    signal: AbortSignal.timeout(30000),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const detail = data.detail;
    const msg = Array.isArray(detail)
      ? detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
      : detail
        ? String(detail)
        : `FLUX request failed with status ${resp.status}`;
    throw new Error(msg);
  }
  const b64 = data.artifacts && data.artifacts[0] && data.artifacts[0].base64;
  if (!b64) throw new Error("FLUX returned no image.");
  return { base64: b64, mimeType: "image/jpeg" };
}

async function generateImage(prompt, aspectRatio) {
  const ratio = ASPECT_RATIOS.includes(aspectRatio) ? aspectRatio : "1:1";
  const failures = [];
  const tryFlux = async () => {
    if (!NVIDIA_IMAGE_KEY) throw new Error("FLUX key not set");
    return await nvidiaFluxGenerateImage(prompt, ratio);
  };

  try {
    return await tryFlux();
  } catch (err) {
    failures.push(`FLUX: ${err.message}`);
  }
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
    .text(`Generated ${new Date().toLocaleString()}  ·  Shiyam AI`, { width });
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
        info: { Title: safeTitle, Author: "Shiyam AI", Creator: "Shiyam AI" },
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
      signal: AbortSignal.timeout(8000),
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

function parseDuckDuckGoHtml(html) {
  const results = [];
  const parts = html.split(/class="result__a"/).slice(1);
  for (const part of parts.slice(0, 8)) {
    const hrefM = part.match(/href="([^"]+)"/);
    const titleM = part.match(/>([\s\S]*?)<\/a>/);
    if (!hrefM || !titleM) continue;
    let link = hrefM[1];
    try {
      const u = new URL(link, "https://duckduckgo.com");
      const uddg = u.searchParams.get("uddg");
      if (uddg) link = uddg;
    } catch (e) {}
    const title = stripHtml(titleM[1]).slice(0, 160);
    const snipM = part.match(/class="result__snippet"[^>]*>([\s\S]*?)<\/a>/i);
    const snippet = snipM ? stripHtml(snipM[1]).slice(0, 280) : "";
    if (title && link && /^https?:\/\//.test(link)) results.push({ title, url: link, snippet });
  }
  return results;
}

// Tavily search API - primary engine. Returns real result content (not scraped HTML),
// which is what makes officeholder/current-affairs answers reliable.
async function searchWebTavily(q, opts = {}) {
  const key = String(process.env.TAVILY_API_KEY || "").trim();
  if (!key) throw new Error("tavily: no API key");
  const depth = opts.advanced ? "advanced" : "basic";
  const res = await fetch("https://api.tavily.com/search", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` },
    body: JSON.stringify({
      query: q,
      max_results: 8,
      search_depth: depth,
      include_answer: false,
      include_raw_content: false,
    }),
    signal: AbortSignal.timeout(12000),
  });
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`tavily: status ${res.status} ${body.slice(0, 120)}`);
  }
  const data = await res.json().catch(() => ({}));
  const results = (Array.isArray(data.results) ? data.results : [])
    .map((r) => ({
      title: String(r.title || "").slice(0, 200),
      url: String(r.url || ""),
      snippet: String(r.content || r.snippet || "").slice(0, 400),
    }))
    .filter((r) => r.title && /^https?:\/\//.test(r.url));
  if (!results.length) throw new Error("tavily: no results");
  return results;
}

async function searchWebDuckDuckGo(q) {
  const headers = {
    "User-Agent": BROWSER_UA,
    Accept: "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
  };
  let lastErr = null;

  // Attempt 1: GET
  try {
    const res = await fetch(`https://html.duckduckgo.com/html/?q=${encodeURIComponent(q)}`, {
      headers,
      signal: AbortSignal.timeout(8000),
    });
    if (res.ok) {
      const results = parseDuckDuckGoHtml(await res.text());
      if (results.length) return results;
      lastErr = new Error("get: no results");
    } else {
      lastErr = new Error("get: status " + res.status);
    }
  } catch (err) {
    lastErr = err;
  }

  // Attempt 2: POST (works when GET is challenged)
  try {
    const res = await fetch("https://html.duckduckgo.com/html/", {
      method: "POST",
      headers: { ...headers, "Content-Type": "application/x-www-form-urlencoded", Referer: "https://duckduckgo.com/" },
      body: `q=${encodeURIComponent(q)}`,
      signal: AbortSignal.timeout(8000),
    });
    if (res.ok) {
      const results = parseDuckDuckGoHtml(await res.text());
      if (results.length) return results;
      lastErr = new Error("post: no results");
    } else {
      lastErr = new Error("post: status " + res.status);
    }
  } catch (err) {
    lastErr = err;
  }

  throw lastErr || new Error("duckduckgo failed");
}

async function searchWebBing(q) {
  const url = `https://www.bing.com/search?q=${encodeURIComponent(q)}&setlang=en&count=10`;
  const res = await fetch(url, {
    headers: {
      "User-Agent": BROWSER_UA,
      Accept: "text/html,application/xhtml+xml",
      "Accept-Language": "en-US,en;q=0.9",
    },
    signal: AbortSignal.timeout(8000),
  });
  if (!res.ok) throw new Error("bing: status " + res.status);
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
  if (!results.length) throw new Error("bing: no results");
  return results;
}

async function searchWeb(query) {
  const q = String(query || "").trim();
  if (!q) throw new Error("Empty search query.");

  const errors = [];

  // Engine 1: Tavily (real search API with result content - most accurate)
  if (String(process.env.TAVILY_API_KEY || "").trim()) {
    try {
      const results = await searchWebTavily(q);
      if (results.length) {
        console.log("[search] tavily ok count=" + results.length + " q=" + q.slice(0, 80));
        return { status: "success", query: q, results, count: results.length, engine: "tavily" };
      }
      errors.push("tavily: no results");
      console.warn("[search] tavily no results q=" + q.slice(0, 80));
    } catch (err) {
      errors.push(`tavily: ${err.message}`);
      console.warn("[search] tavily failed: " + err.message + " q=" + q.slice(0, 80));
      // One advanced-depth retry before falling back
      try {
        const results = await searchWebTavily(q, { advanced: true });
        if (results.length) {
          console.log("[search] tavily advanced ok count=" + results.length + " q=" + q.slice(0, 80));
          return { status: "success", query: q, results, count: results.length, engine: "tavily" };
        }
      } catch (err2) {
        errors.push(`tavily-advanced: ${err2.message}`);
        console.warn("[search] tavily advanced failed: " + err2.message);
      }
    }
  }

  // Engine 2: DuckDuckGo (most reliable for automated access)
  try {
    const results = await searchWebDuckDuckGo(q);
    if (results.length) {
      console.log("[search] duckduckgo ok count=" + results.length + " q=" + q.slice(0, 80));
      return { status: "success", query: q, results, count: results.length, engine: "duckduckgo" };
    }
    errors.push("duckduckgo: no results");
  } catch (err) {
    errors.push(`duckduckgo: ${err.message}`);
  }

  // Engine 3: Bing
  try {
    const results = await searchWebBing(q);
    console.log("[search] bing ok count=" + results.length + " q=" + q.slice(0, 80));
    return { status: "success", query: q, results, count: results.length, engine: "bing" };
  } catch (err) {
    errors.push(String(err.message));
  }

  throw new Error("No search results were returned (" + errors.join("; ") + "). Try a different query.");
}

// Runs Tavily + BOTH scraped engines in parallel and merges results (best
// coverage for the server-side guaranteed pre-search before any model turn).
async function preSearchLive(query) {
  const q = String(query || "").trim().replace(/\s+/g, " ").slice(0, 160);
  if (!q) return [];
  const engines = [searchWebDuckDuckGo(q), searchWebBing(q)];
  if (String(process.env.TAVILY_API_KEY || "").trim()) engines.unshift(searchWebTavily(q));
  const settled = await Promise.allSettled(engines.map(job => withTimeout(job, 4200, "search")));
  const merged = [];
  const seen = new Set();
  const pools = [];
  for (const s of settled) {
    if (s.status === "fulfilled") pools.push(s.value);
  }
  for (const pool of pools) {
    for (const r of pool) {
      const key = String(r.url || "").replace(/[?#].*$/, "");
      if (!key || seen.has(key)) continue;
      seen.add(key);
      merged.push(r);
      if (merged.length >= 8) return merged;
    }
  }
  return merged;
}

// ---- Server-side real-time guarantee -------------------------------------
// The server, NOT the model, decides when a question needs live web data.
// For those questions it searches itself and injects the results into the
// user message before any provider (including no-tools ones like Cloudflare)
// ever sees the conversation - so real-time answers do not depend on the
// model choosing to call search_web.

const REALTIME_TOPIC_PATTERNS = [
  /\b(news|headlines|breaking|latest updates?|just in)\b/,
  /\b(weather|forecast|temperature|rainfall?|humidity|cyclone|storm|heatwave)\b/,
  /\b(elections?|exit polls?|by-?elections?|voting|ballot|manifesto|sworn in|inaugurat)\b/,
  /\b(bitcoin|ethereum|crypto|stocks?|share price|gold (rate|price)|petrol|diesel|interest rates?|inflation|gdp)\b/,
  /\b(prices?|release date|box office|premiere)\b/,
  /\b(standings|fixtures?|world cup|ipl|premier league|champions league)\b/,
  /\b(winners?|results?|appointed|resigned|removed|dismissed|fired|banned|approved|launched|record|rankings?)\b/,
  /\b(current|currently|right now|as of|this week|this month)\b/,
];

const REALTIME_OFFICE_PATTERN =
  /\b(prime minister|president|chief minister|governor|mayor|cabinet|ministers?|ceo|chairman|chief justice|head coach|captain|speaker|officeholder|head of state|head of government)\b|(?<!\d)(?<!\d\s)\b(cm|pm|mla)\b/i;

const REALTIME_TIME_WORDS =
  /\b(today|yesterday|tonight|this (week|month|year|morning|evening)|last (night|week|month|year)|right now|currently|now|as of|just now|20\d\d)\b/;

const REALTIME_QUESTION_START =
  /^(who|what|when|where|why|how|which|is|are|was|were|will|would|can|could|do|does|did|tell|give|show|find|update|whats|what's)\b|\?/;

const CASUAL_OPENER =
  /^(how are you|how's it going|how is it going|how was|what'?s up|whats up|hi|hello|hey|yo|thanks|thank you|ok|okay|good|nice|cool|great|fine|lol|haha|i am|i'm|im)\b/;

const {isTamilNaduCM, lookupCM, relevantOfficeResult, badOutput, protectStream} = require("./live-search");

function isRealtimeQuery(text) {
  const t = String(text || "").toLowerCase().trim();
  if (!t || t.length > 800) return false;
  // Pure date/day questions are answered directly from the system prompt date.
  if (t.length < 70 && /^(what|whats|what's|tell me|give me|which)?\s*(is|was)?\s*(the\s*)?(today'?s?)?\s*(date|day)\b/.test(t) && !/\b(news|latest|weather|election|score|price)\b/.test(t)) {
    return false;
  }
  // Pure clock-time questions are answered directly from the system prompt time.
  if (t.length < 70 && /^(what|whats|what's|tell me|give me|show me)?\s*(is|was)?\s*(the\s*)?(current\s*)?(time|clock|hour)\b/.test(t) && !/\b(news|latest|weather|election|score|price|zone|ist|utc|gmt|london|new york|usa|dubai)\b/.test(t)) {
    return false;
  }
  if (REALTIME_OFFICE_PATTERN.test(t) || /\b(?:latest|live score|breaking news|current weather)\b/.test(t)) return true;
  if (CASUAL_OPENER.test(t) && t.split(/\s+/).length < 3) return false;
  // Topic nouns that basically always mean "current data wanted".
  for (const p of REALTIME_TOPIC_PATTERNS) {
    if (p.test(t)) return true;
  }
  // A question combined with a freshness word: "who won the match yesterday"
  if (REALTIME_QUESTION_START.test(t) && REALTIME_TIME_WORDS.test(t)) {
    return true;
  }
  return false;
}

const STOPWORDS = new Set(
  "a an the is are was were be been being do does did of in on at to for from by with and or who whom whose what which when where why how now current currently today yesterday this that it its as as-of about into over under please tell give show me my your their his her holds holder office".split(" ")
);

function significantWords(text) {
  return String(text || "")
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter((w) => w.length >= 3 && !STOPWORDS.has(w));
}

// Officeholder questions get a canonical, NAME-FREE query built by the server.
// The model is never trusted to build this query - name-anchored queries
// (e.g. "MK Stalin Tamil Nadu Chief Minister") return stale pages about the
// wrong person, which is exactly how the wrong-Chief-Minister answer happened.
function isOfficeholderQuery(text) {
  return REALTIME_OFFICE_PATTERN.test(String(text || "").toLowerCase());
}

// Abbreviations used in real questions ("tamilnady cm") expand to the full
// office name so search engines get a query they understand.
const OFFICE_EXPANSION = {
  cm: "chief minister",
  pm: "prime minister",
  mla: "member of legislative assembly",
  mps: "member of parliament",
  mp: "member of parliament",
  ceo: "chief executive officer",
  cmo: "chief minister office",
};

function buildCanonicalQueries(userText) {
  const raw = String(userText || "")
    .replace(/[?#!.]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 200);
  if (isTamilNaduCM(raw)) return ['"Tamil Nadu" "Chief Minister" site:tnla.neva.gov.in', '"Tamil Nadu" "Chief Minister" site:tn.gov.in', '"Tamil Nadu" "Chief Minister" current'];
  const lower = raw.toLowerCase();
  const year = new Date().getFullYear();
  const queries = [];

  // Match on lowercased text so "Chief Minister" / "CM" both hit.
  const officeM = lower.match(REALTIME_OFFICE_PATTERN);
  let office = officeM ? officeM[0].trim() : "";
  const officeKey = office.toLowerCase();
  if (OFFICE_EXPANSION[officeKey]) office = OFFICE_EXPANSION[officeKey];
  let place = "";
  if (office) {
    const idx = lower.indexOf(officeM[0].toLowerCase());
    const after = raw.slice(idx + officeM[0].length);
    const placeM =
      after.match(/^\s+(?:of|in|for)\s+([a-zA-Z\s]{2,45}?)(?:\s+(?:now|today|currently|current|this|in|20\d\d|please|$))/) ||
      after.match(/^\s+(?:of|in|for)\s+(.+)$/);
    if (placeM) place = placeM[1].replace(/\s+/g, " ").trim();
    // Place BEFORE the office: "who is tamilnady cm" -> place "tamilnady"
    if (!place) {
      const before = raw.slice(0, idx).trim();
      const beforeM = before.match(/\b(?:who|what|which|is|the|of|current|currently|now|today|s)\b\s*/gi);
      const words = before.split(/\s+/).filter(Boolean);
      if (words.length) {
        const kept = words.filter((w) => !/^(who|what|which|is|the|of|current|currently|now|today|s)$/i.test(w));
        if (kept.length) place = kept.join(" ");
      }
    }
  }

  if (office && place) {
    queries.push(`${office} of ${place} ${year}`);
    queries.push(`who is ${office} of ${place} now`);
    queries.push(`${office} ${place} current`);
  } else if (office) {
    queries.push(`${office} ${year} current`);
    queries.push(`who is the ${office} now`);
  }
  // Last angle: the user's own words (usually already name-free) + year
  queries.push(`${raw} ${year}`);
  if (!office) queries.push(`current ${raw}`);

  // De-dupe while preserving order
  const seen = new Set();
  return queries.filter((q) => {
    const k = q.toLowerCase();
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  }).slice(0, 4);
}

// Drops junk results (zero keyword overlap with the office/place being asked
// about) so irrelevant pages like "Ilim Learning Sanctuary" never reach the model.
function filterRelevant(results, keywords) {
  if (!Array.isArray(results) || !results.length) return [];
  if (!keywords.length) return results.slice(0, 8);
  const scored = results.map((r) => {
    const hay = (String(r.title || "") + " " + String(r.snippet || "")).toLowerCase();
    let hits = 0;
    for (const k of keywords) if (hay.includes(k)) hits++;
    return { r, score: hits / keywords.length };
  });
  const good = scored.filter((s) => s.score >= 0.34).map((s) => s.r);
  if (good.length) return good.slice(0, 8);
  // Nothing clearly relevant - keep the top results rather than nothing
  return results.slice(0, 6);
}

// Match the office and subject before admitting an officeholder search result.
function relevantOnly(results, keywords, question) {
  if (!Array.isArray(results) || !results.length) return [];
  return results.filter(r => relevantOfficeResult(r, question) ?? resultHasKeywordHit(r, keywords)).slice(0, 8);
}

function resultHasKeywordHit(r, keywords) {
  if (!keywords || !keywords.length) return true;
  const hay = (String((r && r.title) || "") + " " + String((r && r.snippet) || "") + " " + String((r && r.url) || "")).toLowerCase();
  return keywords.some((k) => hay.includes(k));
}

// Looks back through the conversation for evidence that a live, keyword-
// relevant search already happened (injected block, search_web results, or
// fetched page content). Used to decide whether an officeholder answer is
// grounded or must fall back to the honest "could not verify" message.
function historyHasRelevantEvidence(history, keywords, question) {
  if (!Array.isArray(history) || !keywords || !keywords.length) return false;
  const hit = (text) => {
    const hay = String(text || "").toLowerCase();
    return keywords.some((k) => hay.includes(k));
  };
  const start = history.findLastIndex(h => h?.role === "user");
  for (const h of history.slice(Math.max(0, start))) {
    if (!h) continue;
    if (h.role === "toolResult") {
      if (h.result?.status !== "success") continue;
      const rows = h.result.results || [{snippet:h.result.text}];
      if (rows.some(r => relevantOfficeResult(r, question) ?? hit(JSON.stringify(r)))) return true;
      continue;
    }
    const parts = Array.isArray(h.parts) ? h.parts : [];
    for (const p of parts) {
      if (p && p.type === "text" && typeof p.text === "string" && p.text.startsWith("[LIVE WEB SEARCH RESULTS") && hit(p.text)) return true;
    }
  }
  return false;
}

// Last resort for officeholder questions with NO verifiable live evidence:
// never guess a person's name from memory (it may be stale).
const OFFICEHOLDER_FALLBACK =
  "I could not verify who currently holds that office right now - live web search returned no usable results. " +
  "I won't answer from memory because the officeholder may have changed. Please try again in a moment.";


// Fetches the top pages so the model reads REAL page content (who holds the
// office NOW) instead of 220-char snippets. Hard time-capped.
async function fetchTopPages(results, maxPages = 2, capMs = 12000) {
  const picks = (Array.isArray(results) ? results : []).slice(0, maxPages);
  if (!picks.length) return [];
  const pages = [];
  const tasks = picks.map((r) =>
    fetchPage(r.url)
      .then((p) => {
        if (p && p.status === "success" && p.text && p.text.length > 200) pages.push(p);
      })
      .catch(() => {})
  );
  await Promise.race([
    Promise.allSettled(tasks),
    new Promise((r) => setTimeout(r, capMs)),
  ]);
  return pages;
}

// Returns true only when a success block with real results was injected;
// false otherwise (including the INSUFFICIENT block) so callers can tell
// whether officeholder answers actually have live evidence.
async function ensureLiveData(session) {
  try {
    const history = (session && session.history) || [];
    const lastUser = [...history].reverse().find((h) => h && h.role === "user");
    if (!lastUser || !Array.isArray(lastUser.parts)) return false;

    const userText = lastUser.parts
      .filter((p) => p && p.type === "text")
      .map((p) => p.text || "")
      .join("\n");
    if (!userText) return false;

    // Never inject twice into the same message (regenerate/retry flows).
    if (lastUser.parts.some((p) => p && p.type === "text" && typeof p.text === "string" && p.text.startsWith("[LIVE WEB SEARCH"))) {
      return lastUser.parts.some((p) => p && p.type === "text" && typeof p.text === "string" && p.text.startsWith("[LIVE WEB SEARCH RESULTS"));
    }

    if (!isRealtimeQuery(userText)) return false;

    const stamp = new Date().toISOString().replace("T", " ").slice(0, 19) + " UTC";
    const t0 = Date.now();
    const office = isOfficeholderQuery(userText);
    const queries = buildCanonicalQueries(userText);
    const keywords = significantWords(userText + " " + queries.join(" "));

    // Multi-angle search: try up to 3 query angles, keep the first that
    // returns relevant results. Name-free canonical queries come first.
    // Hard cap: live-search never eats more than ~20s of the request budget.
    const searchDeadline = Date.now() + 10500;
    let results = [];
    let usedQuery = "";
    let searchErr = null;
    for (const q of queries.slice(0, 3)) {
      if (Date.now() + 3000 > searchDeadline) break;
      try {
        const rawResults = await preSearchLive(q);
        // Officeholder: STRICT filtering - a wrong-person page is worse than none.
        const found = office ? relevantOnly(rawResults, keywords, userText) : filterRelevant(rawResults, keywords);
        if (found.length) {
          results = found;
          usedQuery = q;
          break;
        }
        if (rawResults.length && office) searchErr = new Error("no keyword-relevant results");
      } catch (err) {
        searchErr = err;
      }
    }

    let block;
    if (results.length) {
      // Fetch real page content for the best results (officeholder: always).
      const remaining = Math.max(100, searchDeadline - Date.now());
      const pages = await fetchTopPages(results, office ? 2 : 1, Math.min(office ? 14000 : 9000, remaining));
      const pageSections = pages
        .map((p, i) => `--- PAGE ${i + 1}: ${p.url} ---\n${String(p.text).slice(0, 2500)}`)
        .join("\n\n");

      block =
        `[LIVE WEB SEARCH RESULTS — ${stamp}] The server pre-fetched live web results for this message (query: "${usedQuery}"). ` +
        `Answer PRIMARILY from the content below and include a Sources section listing the URLs you used.\n` +
        `RULES:\n` +
        `- For officeholder questions (who holds an office NOW): the answer MUST be the person named as the current officeholder in the page content below. Never answer from memory.\n` +
        `- State the direct answer first, then the key details.\n` +
        `- If the pages disagree, prefer the most recent one.\n` +
        `- If these results do not answer the question, call search_web yourself with a refined multi-word query (NO person names in officeholder queries) and fetch_page on the best URLs, then answer from what you find. Never reply that you cannot verify while your tools work.\n` +
        `RESULTS:\n` +
        results.map((r, i) => `${i + 1}. ${r.title}\n   URL: ${r.url}\n   ${r.snippet || ""}`).join("\n") +
        (pageSections ? `\n\nPAGE CONTENT:\n${pageSections}` : "");
      console.log(`[search] pre-search injected ${results.length} results + ${pages.length} pages in ${Date.now() - t0}ms for: ${userText.slice(0, 80)}`);
    } else {
      block =
        `[LIVE WEB SEARCH INSUFFICIENT — ${stamp}] The server's pre-search found no useful results just now` +
        `${searchErr ? ` (${String(searchErr.message).slice(0, 100)})` : ""}. ` +
        `You MUST search yourself right now: call search_web with a refined multi-word query (for officeholder questions use ONLY the office and place, never a person's name), ` +
        `then fetch_page on the best 2-3 URLs, and answer from what you find with a Sources section. ` +
        `Do NOT reply that you cannot verify or that you have no results without trying your own tools first - refusing without searching is a failure. ` +
        `Only if your own search_web AND fetch_page calls both genuinely fail may you say you could not verify. ` +
        `Non-time-sensitive questions may be answered normally; today's date and the current time are at the top of your instructions.`;
      console.log(`[search] pre-search returned NO results in ${Date.now() - t0}ms for: ${userText.slice(0, 80)}`);
    }

    lastUser.parts.push({ type: "text", text: block });
    return Boolean(results.length);
  } catch (err) {
    console.warn("[search] ensureLiveData failed:", String(err.message).slice(0, 150));
    return false;
  }
}

// Last-chance server-side search for officeholder questions when neither the
// pre-search nor the model's own tools produced usable evidence. Hard-capped
// so the total stays under Vercel's 60s kill (reserves ~2.5s for a retry turn).
async function lastChanceOfficeholderSearch(session, userText, deadline) {
  const history = (session && session.history) || [];
  const lastUser = [...history].reverse().find((h) => h && h.role === "user");
  if (!lastUser || !Array.isArray(lastUser.parts)) return false;
  if (lastUser.parts.some((p) => p && p.type === "text" && typeof p.text === "string" && p.text.startsWith("[LIVE WEB SEARCH RESULTS"))) {
    return true;
  }

  const queries = buildCanonicalQueries(userText);
  const keywords = significantWords(userText + " " + queries.join(" "));
  const cap = Math.min(12000, deadline + 4000 - Date.now() - 2500);
  if (cap < 4000) return false;
  const end = Date.now() + cap;
  const t0 = Date.now();

  let results = [];
  let usedQuery = "";
  for (const q of queries.slice(0, 3)) {
    if (Date.now() > end) break;
    try {
      const found = relevantOnly(await preSearchLive(q), keywords, userText);
      if (found.length) {
        results = found;
        usedQuery = q;
        break;
      }
    } catch (err) {}
  }
  if (!results.length) {
    console.log(`[search] last-chance search found nothing in ${Date.now() - t0}ms for: ${userText.slice(0, 80)}`);
    return false;
  }

  const pages = await fetchTopPages(results, 2, Math.max(3000, end - Date.now()));
  const stamp = new Date().toISOString().replace("T", " ").slice(0, 19) + " UTC";
  const pageSections = pages
    .map((p, i) => `--- PAGE ${i + 1}: ${p.url} ---\n${String(p.text).slice(0, 2500)}`)
    .join("\n\n");
  const block =
    `[LIVE WEB SEARCH RESULTS — ${stamp}] The server ran an ADDITIONAL live search for this message (query: "${usedQuery}"). ` +
    `Answer PRIMARILY from the content below and include a Sources section listing the URLs you used.\n` +
    `RULES:\n` +
    `- For officeholder questions (who holds an office NOW): the answer MUST be the person named as the current officeholder in the page content below. Never answer from memory.\n` +
    `- State the direct answer first, then the key details.\n` +
    `- If these results do not answer the question, say you could not verify - do not name anyone from memory.\n` +
    `RESULTS:\n` +
    results.map((r, i) => `${i + 1}. ${r.title}\n   URL: ${r.url}\n   ${r.snippet || ""}`).join("\n") +
    (pageSections ? `\n\nPAGE CONTENT:\n${pageSections}` : "");
  lastUser.parts.push({ type: "text", text: block });
  console.log(`[search] last-chance search injected ${results.length} results + ${pages.length} pages in ${Date.now() - t0}ms for: ${userText.slice(0, 80)}`);
  return true;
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
  let lastErr;
  for (let attempt = 0; attempt < 2; attempt++) {
    if (attempt > 0) await new Promise((r) => setTimeout(r, 1500));
    try {
      res = await fetch(parsed.href, {
        headers: { "User-Agent": BROWSER_UA, Accept: "text/html,application/xhtml+xml,text/plain,*/*" },
        redirect: "follow",
        signal: AbortSignal.timeout(10000),
      });
    } catch (err) {
      if (err.name === "TimeoutError" || err.name === "AbortError") {
        lastErr = new Error("The page took too long to load. It may be down or blocking automated access.");
        break;
      }
      lastErr = new Error("Could not reach that URL. Check the link and try again.");
      continue;
    }
    if (res.status === 429 || res.status === 403) {
      lastErr = new Error(`Page fetch failed with status ${res.status} (rate limited).`);
      res = null;
      continue;
    }
    break;
  }

  if (!res) {
    // Fallback: jina.ai reader proxy (works when the origin blocks our IP)
    try {
      console.log("[fetch] trying jina proxy for " + parsed.hostname);
      const jr = await fetch("https://r.jina.ai/" + parsed.href, {
        headers: { "User-Agent": BROWSER_UA },
        signal: AbortSignal.timeout(20000),
      });
      if (jr.ok) {
        const text = (await jr.text()).replace(/\r/g, "").slice(0, 8000).trim();
        if (text) {
          console.log("[fetch] jina proxy ok chars=" + text.length);
          return { status: "success", url: parsed.href, title: "", text, chars: text.length };
        }
      }
    } catch (e) {
      console.log("[fetch] jina proxy failed: " + String(e.message).slice(0, 120));
    }
    throw lastErr || new Error("Page fetch failed.");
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

// The model must never build its own query for officeholder questions - a
// name-anchored query ("MK Stalin Tamil Nadu Chief Minister") returns stale
// pages about the wrong person. The server forces a name-free canonical query.
function sanitizeSearchQuery(query, userText) {
  const q = String(query || "").trim();
  if (!isOfficeholderQuery(userText)) return q;
  const canonical = buildCanonicalQueries(userText)[0];
  if (!canonical) return q;
  console.log(`[search] officeholder query sanitized: "${q.slice(0, 80)}" -> "${canonical}"`);
  return canonical;
}

async function executeTool(call, artifacts, ctx = {}) {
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
    const question = ctx.userText || "";
    const result = await searchWeb(sanitizeSearchQuery(args.query, question));
    if (!isOfficeholderQuery(question)) return result;
    const results = relevantOnly(result.results, significantWords(question), question);
    if (!results.length) return {status:"error", error:"No results matched the requested office and location."};
    return {...result, results, count:results.length};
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

function boundHistory(history) {
  const MAX_ENTRIES = Number(process.env.MAX_HISTORY_ENTRIES) || 60;
  const KEEP_IMAGE_USERS = 2;
  let out = history;

  let userTotal = 0;
  for (const h of out) if (h.role === "user") userTotal++;
  let seen = 0;
  out = out.map((h) => {
    if (h.role !== "user" || !Array.isArray(h.parts)) return h;
    seen++;
    const keepImage = userTotal - seen < KEEP_IMAGE_USERS;
    if (keepImage || !h.parts.some((p) => p.type === "image")) return h;
    return {
      ...h,
      parts: h.parts.map((p) =>
        p.type === "image" ? { type: "text", text: "[older image attachment omitted to keep the context small]" } : p
      ),
    };
  });

  if (out.length > MAX_ENTRIES) {
    let start = out.length - MAX_ENTRIES;
    while (start < out.length && out[start].role !== "user" && out[start].role !== "model") start++;
    if (start >= out.length) {
      start = out.length - 1;
      while (start > 0 && out[start].role !== "user" && out[start].role !== "model") start--;
    }
    out = out.slice(start);
  }
  return out;
}

const providerCooldown = {};

function withTimeout(promise, ms, label) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      const err = new Error(`${label || "provider"} timeout after ${Math.round(ms / 1000)}s`);
      err.status = 504;
      reject(err);
    }, ms);
    promise.then(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (e) => {
        clearTimeout(timer);
        reject(e);
      }
    );
  });
}

// Split the first-response budget between configured backends. Streaming
// text earns the rest of the request budget, without extending the deadline.
async function attemptProvider(provider, history, opts, name, firstMs, totalMs) {
  const controller = new AbortController();
  const attempt = {...opts, signal:controller.signal};
  if (name !== PROVIDER) delete attempt.model;
  let timer, active = true, started = false;
  const stalled = new Promise((_, reject) => {
    timer = setTimeout(() => reject(Object.assign(new Error(name+" timeout after "+firstMs+"ms"), {status:504})), firstMs);
  });
  if (opts.onDelta) attempt.onDelta = text => {
    if (!active || !text) return;
    if (!started && String(text).trim()) {
      started = true;
      clearTimeout(timer);
    }
    opts.onDelta(text);
  };
  if (opts.onReset) attempt.onReset = () => { if (active) opts.onReset(); };
  try {
    return await withTimeout(Promise.race([provider(history, attempt), stalled]), totalMs, name);
  } finally {
    active = false;
    clearTimeout(timer);
    controller.abort();
  }
}

async function modelTurn(history, opts = {}, _retried = false) {
  history = boundHistory(history);
  const hasImage = historyHasImage(history);
  // Image requests only go to providers that truly receive the picture;
  // groq/cloudflare/pollinations flatten images away and would pretend not to see it.
  const order = hasImage
    ? PROVIDER === "openrouter"
      ? ["openrouter", "opencode", "gemini", "cloudflare", "nvidia"]
      : PROVIDER === "cloudflare"
        ? ["cloudflare", "gemini", "openrouter", "opencode", "nvidia"]
        : ["gemini", "cloudflare", "openrouter", "opencode", "nvidia"]
    : PROVIDER === "openrouter"
      ? ["openrouter", "opencode", "gemini", "nvidia", "groq", "cloudflare", "pollinations"]
      : PROVIDER === "gemini"
        ? ["gemini", "cloudflare", "openrouter", "opencode", "nvidia", "groq", "pollinations"]
        : PROVIDER === "cloudflare"
          ? ["cloudflare", "openrouter", "opencode", "gemini", "nvidia", "groq", "pollinations"]
          : ["openrouter", "opencode", "gemini", "nvidia", "groq", "cloudflare", "pollinations"];

  let lastErr = null;
  let attempted = 0;
  let cooldownSkipped = false;
  const emptyRetried = {};
  let pi = 0;
  while (pi < order.length) {
    if (opts.deadline && Date.now() >= opts.deadline - 300) {
      throw Object.assign(new Error("Chat deadline exceeded"), {status:504});
    }
    const p = order[pi];
    if (p === "openrouter" && !OPENROUTER_KEY) { pi++; continue; }
    if (p === "opencode" && !OPENCODE_KEY) { pi++; continue; }
    if (p === "cloudflare" && !CLOUDFLARE_READY) { pi++; continue; }
    if (p === "gemini" && !GEMINI_KEY) { pi++; continue; }
    if (p === "groq" && !GROQ_KEY) { pi++; continue; }
    if (p === "nvidia" && !NVIDIA_KEYS.length) { pi++; continue; }
    if (providerCooldown[p] && Date.now() < providerCooldown[p]) {
      if (p !== "pollinations") cooldownSkipped = true;
      pi++;
      continue;
    }
    console.log(`[chat] trying provider ${p}`);
    attempted++;
    try {
      // Cap every provider attempt by the remaining request deadline so a slow
      // provider can never push the request past Vercel's 60s kill.
      const remaining = opts.deadline ? opts.deadline - Date.now() : Infinity;
      const providers = {openrouter:openRouterTurn, opencode:openCodeTurn,
        cloudflare:cloudflareTurn, pollinations:pollinationsTurn, groq:groqTurn,
        nvidia:nvidiaTurn, gemini:geminiTurn};
      const configured = {gemini:GEMINI_KEY, cloudflare:CLOUDFLARE_READY,
        openrouter:OPENROUTER_KEY, opencode:OPENCODE_KEY, nvidia:NVIDIA_KEYS.length,
        groq:GROQ_KEY, pollinations:POLLINATIONS_KEY};
      const backup = order.slice(pi+1).some(key => configured[key] && !(providerCooldown[key] > Date.now()));
      const total = Math.max(1, Math.min(remaining - 100, 50000));
      const first = backup ? Math.min(opts.deep || hasImage ? 15000 : 8500, Math.ceil(total/2)) : total;
      const turn = await attemptProvider(providers[p], history, opts, p, first, total);
      if (badOutput.test(turn?.text || "")) {
        if (turn.toolCalls?.length) turn.text = "";
        else throw new Error("Invalid model output");
      }
      if (!turn || (!String(turn.text || "").trim() && !(turn.toolCalls && turn.toolCalls.length))) {
        throw new Error("empty response");
      }
      console.log(`[chat] answered by provider: ${p}`);
      return turn;
    } catch (err) {
      console.warn(`[chat] provider ${p} failed: ${err.message}`);
      if (opts.onReset) {
        try {
          opts.onReset();
        } catch (e) {}
      }
      const msg = String(err.message || "");
      if (msg === "empty response" && !emptyRetried[p]) {
        emptyRetried[p] = true;
        console.warn(`[chat] ${p} returned an empty response - retrying ${p} once`);
        continue;
      }
      if (p === "pollinations") {
        providerCooldown[p] = Date.now() + 60 * 1000;
        console.warn(`[chat] ${p} is rate-limited - skipping it for 60 seconds`);
      } else if (/free-models-per-day|daily free allocation|neurons|daily request|used up your daily/i.test(msg)) {
        providerCooldown[p] = Date.now() + 60 * 60 * 1000;
        console.warn(`[chat] ${p} daily limit reached - skipping it for 60 minutes`);
      } else if (/balance is empty|billed from your balance|your balance/i.test(msg)) {
        // opencode returns "balance is empty" until the account is topped up -
        // retrying every request wastes seconds, so cool down hard.
        providerCooldown[p] = Date.now() + 60 * 60 * 1000;
        console.warn(`[chat] ${p} balance empty - skipping it for 60 minutes`);
      } else if (/free usage limit|limit reached|subscription|insufficient credit|status 402/i.test(msg)) {
        providerCooldown[p] = Date.now() + 5 * 60 * 1000;
        console.warn(`[chat] ${p} is rate-limited - skipping it for 5 minutes`);
      } else if (err.rateLimited || /rate.limited|rate limit|too many requests|status 429/i.test(msg)) {
        providerCooldown[p] = Date.now() + 90 * 1000;
        console.warn(`[chat] ${p} is rate-limited - skipping it for 90 seconds`);
      } else if (/ENOTFOUND|ECONNREFUSED|getaddrinfo|fetch failed|ECONNRESET|ETIMEDOUT|UND_ERR|unreachable/i.test(msg)) {
        providerCooldown[p] = Date.now() + 5 * 60 * 1000;
        console.warn(`[chat] ${p} is unreachable - skipping it for 5 minutes`);
      } else if (/high demand|\b503\b|UNAVAILABLE/i.test(msg)) {
        providerCooldown[p] = Date.now() + 60 * 1000;
        console.warn(`[chat] ${p} is overloaded - skipping it for 60 seconds`);
      } else if (/provider timeout|timeout after/i.test(msg)) {
        providerCooldown[p] = Date.now() + 15000;
        console.warn(`[chat] ${p} timed out - skipping it for 15 seconds`);
      }
      lastErr = err;
      pi++;
    }
  }

  if (!attempted && !_retried) {
    const now = Date.now();
    let minWait = Infinity;
    let minP = null;
    for (const p of order) {
      if (!providerCooldown[p]) continue;
      const rem = providerCooldown[p] - now;
      if (rem > 0 && rem < minWait) {
        minWait = rem;
        minP = p;
      }
    }
    if (minP && minWait <= 1000 && (!opts.deadline || Date.now()+minWait+5000 < opts.deadline)) {
      console.log(`[chat] all providers cooling down - waiting ${Math.ceil(minWait / 1000)}s for ${minP}`);
      await new Promise((r) => setTimeout(r, minWait + 300));
      delete providerCooldown[minP];
      return modelTurn(history, opts, true);
    }
    const err = new Error(
      hasImage
        ? "I couldn't view your image right now - the image-analysis providers are busy. Please try again in a moment."
        : "All AI providers are temporarily out of capacity. Please wait a moment and try again."
    );
    err.status = 503;
    throw err;
  }
  if (lastErr && (attempted > 1 || cooldownSkipped) && /1 reply every|45 seconds/i.test(String(lastErr.message))) {
    const err = new Error("All AI providers are temporarily out of capacity. Please wait a moment and try again.");
    err.status = 503;
    throw err;
  }
  if (hasImage) {
    const err = new Error("I couldn't view your image right now - the image-analysis providers are busy. Please try again in a moment.");
    err.status = 503;
    throw err;
  }
  throw lastErr || new Error("No AI model available.");
}

async function timedChat(session, opts, run = runModelTurn, budget = opts.deep ? 51000 : 38000) {
  const parts = session.history.at(-1)?.parts || [];
  if (!opts.deep && parts.length === 1 && parts[0].type === "text" &&
      /^(?:hi+|hey+|hello+|hai|hye)(?:[ ,]+(?:chat(?:r|gpt)?|bot|shiyam ai))?[!.,?\s]*$/i.test(parts[0].text.trim())) {
    return {reply:"Hi! How can I help you today?",images:[],pdfs:[],imageResults:[],usage:null};
  }
  // A late provider must never append to a rolled-back conversation.
  const draft = {history: structuredClone(session.history)};
  const request = {...opts, deadline:Date.now()+budget-500};
  const result = await withTimeout(run(draft, request), budget, "chat");
  session.history = draft.history;
  return result;
}

async function runModelTurn(session, opts = {}) {
  const artifacts = { images: [], pdfs: [], files: [], imageResults: [] };
  let text = "";
  let usedTools = false;
  let usage = { input: 0, output: 0 };

  // Deadline starts BEFORE live-search so the total stays under Vercel's 60s kill.
  const deadline = opts.deadline || Date.now() + (opts.deep ? 50000 : 37000);
  opts.deadline = deadline;

  // Server-side real-time guarantee: for time-sensitive questions the server
  // searches the live web itself and injects results into the conversation
  // BEFORE any model/provider runs - so the answer has real-time data no
  // matter which provider answers or whether the model calls search_web.
  const lastQuestion = session.history.findLast(h => h.role === "user")?.parts?.find(p => p.type === "text")?.text || "";
  if (isTamilNaduCM(lastQuestion)) {
    const reply = await lookupCM(fetch, stripHtml);
    if (reply) return {reply, ...artifacts, usage: null};
  }
  const injectedLiveData = await ensureLiveData(session);

  const userText = (session.history || [])
    .filter((h) => h && h.role === "user" && Array.isArray(h.parts))
    .map((h) => h.parts.filter((p) => p && p.type === "text").map((p) => p.text || "").join("\n"))
    .filter(Boolean)
    .pop() || "";
  // The user's actual question (WITHOUT the injected search block, which
  // itself contains words like "officeholder" and would contaminate matching).
  const cleanUserText = userText.split("[LIVE WEB SEARCH")[0].trim() || userText;
  const officeholderQuestion = isOfficeholderQuery(cleanUserText);
  // Factual turns (live-search injected) get lower temperature for accuracy.
  opts.factual = Boolean(officeholderQuestion || isRealtimeQuery(cleanUserText));
  // Do not stream unverified drafts or the internal verification pass.
  opts = opts.factual ? {...opts, onDelta: undefined, onReset: undefined} : protectStream(opts);
  // True unless an officeholder answer is proven to have NO live evidence
  // (set inside the tool loop below; read by the verification gate).
  let liveEvidence = true;

  try {
    const MAX_TOOL_ROUNDS = 8;
    let failedToolRounds = 0;
    for (let i = 0; i < MAX_TOOL_ROUNDS; i++) {
      if (Date.now() > deadline) {
        console.warn("[chat] time budget reached, forcing a final answer");
        break;
      }
      const turn = await modelTurn(session.history, opts);
      usage = addUsage(usage, turn.usage);

      if (turn.toolCalls && turn.toolCalls.length) {
        usedTools = true;
        if (opts.onReset) {
          try {
            opts.onReset();
          } catch (e) {}
        }
        for (const tc of turn.toolCalls) {
          console.log("[chat] tool", tc.name, JSON.stringify(tc.args || {}).slice(0, 300));
          session.history.push({ role: "toolCall", id: tc.id, name: tc.name, args: tc.args });
        }
        const results = await Promise.all(
          turn.toolCalls.map(async (tc) => {
            try {
              return await executeTool(tc, artifacts, { userText: cleanUserText });
            } catch (err) {
              const msg = String((err && err.message) || err || "The tool failed.");
              console.warn("[chat] tool failed", tc.name, "-", msg.slice(0, 200));
              return { status: "error", error: msg.length > 300 ? msg.slice(0, 300) + "…" : msg };
            }
          })
        );
        const allFailed = results.every((r) => !r || r.status !== "success");
        failedToolRounds = allFailed ? failedToolRounds + 1 : 0;
        for (let j = 0; j < turn.toolCalls.length; j++) {
          const tc = turn.toolCalls[j];
          const result = results[j];
          if (result && result.status === "success" && Array.isArray(result.images)) {
            artifacts.imageResults.push({ query: result.query || tc.args.query || "", urls: result.images });
          }
          session.history.push({ role: "toolResult", id: tc.id, name: tc.name, result: trimToolResult(result) });
        }
        if (failedToolRounds >= 2) {
          console.warn("[chat] tools failing repeatedly, forcing a final answer without tools");
          break;
        }
        continue;
      }

      text = String(turn.text || "").trim();
      if (text) {
        // Auto-continue when the provider cut the reply off at max_tokens
        // (finish_reason "length") - this is what made messages stop mid-sentence.
        let continued = 0;
        while (turn.finishReason === "length" && continued < 2 && Date.now() < deadline - 3000) {
          continued++;
          console.log(`[chat] reply truncated at max_tokens - continuing (${continued}/2)`);
          try {
            const contHistory = [
              ...session.history,
              { role: "model", parts: [{ type: "text", text }] },
              {
                role: "user",
                parts: [
                  {
                    type: "text",
                    text: "Your previous reply was cut off mid-sentence. Continue EXACTLY where it stopped, without repeating anything already written, without a preamble, and without restarting. Output only the remaining text.",
                  },
                ],
              },
            ];
            const contTurn = await modelTurn(contHistory, opts);
            usage = addUsage(usage, contTurn.usage);
            const piece = String(contTurn.text || "").trim();
            if (!piece) break;
            text = text + (/\s$/.test(text) || /^\s/.test(piece) ? "" : " ") + piece;
            turn.finishReason = contTurn.finishReason;
          } catch (err) {
            console.warn("[chat] continuation failed:", String(err.message).slice(0, 120));
            break;
          }
        }
        break;
      }
      if (i < MAX_TOOL_ROUNDS - 1) {
        console.warn("[chat] empty model turn, retrying", i + 1);
        continue;
      }
      break;
    }

    // Officeholder evidence guard: an officeholder answer is only allowed
    // when live, keyword-relevant web evidence exists in the conversation.
    // Without it the model answers from memory (possibly stale) - which is
    // exactly how the wrong-CM production failure happened.
    const hasArtifacts = Boolean(
      artifacts.images.length || artifacts.pdfs.length || artifacts.files.length || artifacts.imageResults.length
    );
    let officeKeywords = [];
    liveEvidence = true;
    if (officeholderQuestion && !hasArtifacts) {
      // Keywords from the USER'S question only (userText also contains the
      // injected search block, whose words would weaken the evidence check).
      officeKeywords = significantWords(cleanUserText + " " + buildCanonicalQueries(cleanUserText).join(" "));
      liveEvidence = injectedLiveData || historyHasRelevantEvidence(session.history, officeKeywords, cleanUserText);
      if (!liveEvidence) {
        const found = await lastChanceOfficeholderSearch(session, cleanUserText, deadline);
        if (found) liveEvidence = historyHasRelevantEvidence(session.history, officeKeywords, cleanUserText);
        if (liveEvidence && text) {
          // The draft answer was produced without evidence - re-ask once so
          // the final answer is grounded in the fresh results.
          try {
            const retryTurn = await modelTurn(session.history, opts);
            usage = addUsage(usage, retryTurn.usage);
            const retryText = String(retryTurn.text || "").trim();
            if (retryText) {
              text = retryText;
              console.log("[chat] officeholder answer re-grounded on last-chance evidence");
            }
          } catch (err) {
            console.warn("[chat] re-ground turn failed:", String(err.message).slice(0, 120));
          }
        }
      }
      if (!liveEvidence) {
        // No verifiable evidence at all: never name a person from memory.
        console.warn("[chat] officeholder question with no live evidence -> honest fallback");
        text = OFFICEHOLDER_FALLBACK;
      }
    }

    if (!text) {
      for (let attempt = 0; attempt < 3 && !text; attempt++) {
        const finalTurn = await modelTurn(session.history, { ...opts, noTools: true });
        usage = addUsage(usage, finalTurn.usage);
        text = String(finalTurn.text || "").trim();
        if (!text) console.warn("[chat] empty final turn, retry", attempt + 1);
      }
    }
  } catch (err) {
    if (opts.factual && !artifacts.images.length && !artifacts.pdfs.length) {
      trimHistoryForStorage(session.history);
      return {reply: "I couldn't verify a live answer. Please try again shortly.", ...artifacts, usage: null};
    }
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
      const err = new Error("The AI returned an empty response. Please try again.");
      err.artifacts = artifacts;
      throw err;
    }
  }

  // Do not present an unsupported live update as current.
  if (!officeholderQuestion && opts.factual && !injectedLiveData &&
      /\b(latest|current(?:ly)?|live|today|right now|weather|news|scores?|prices?)\b/i.test(cleanUserText)) {
    const recent = session.history.slice(session.history.findLastIndex(h => h.role === "user") + 1);
    const found = recent.some(h => h.role === "toolResult" && h.result?.status === "success" &&
      (h.result.results?.some(r => r.url && (r.title || r.snippet)) || (h.result.url && h.result.text)));
    if (!found && !artifacts.images.length && !artifacts.pdfs.length && !artifacts.imageResults.length) {
      text = "I couldn't verify a live update from the available sources. Please try again shortly.";
    }
  }

  // Officeholder verification: after the draft answer, one automatic fact-check
  // turn checks the answer against the sources and corrects it if unsupported.
  // Runs on a COPY of history so the conversation stays clean. Accuracy first.
  if (text && officeholderQuestion && liveEvidence && Date.now() + 4500 < deadline) {
    try {
      const verifyPrompt =
        `VERIFY YOUR LAST ANSWER before it is shown to the user. Question: "${cleanUserText.slice(0, 300)}"\n` +
        `Check strictly:\n` +
        `1. Does the web evidence in this conversation DIRECTLY state who currently holds the office?\n` +
        `2. Is the person you named in your last answer actually stated as the CURRENT officeholder in that evidence?\n` +
        `3. Did you include a Sources section with real URLs from the conversation?\n` +
        `If everything is supported, reply with your last answer UNCHANGED (same text, same Sources).\n` +
        `If it is NOT supported (evidence names someone else, or you answered from memory, or you refused to answer), ` +
        `call search_web again with a name-free query (office + place only), fetch_page on the best results, ` +
        `and reply with a CORRECTED answer: direct answer first, then details, then Sources with the URLs you actually read.\n` +
        `Never refuse while your tools work.`;
      let verifyHistory = [
        ...session.history,
        { role: "model", parts: [{ type: "text", text }] },
        { role: "user", parts: [{ type: "text", text: verifyPrompt }] },
      ];
      const verifyOpts = { ...opts, deadline: deadline - 1200, onDelta: undefined, onReset: undefined };

      // Allow the verifier one round of real tool calls (it may re-search).
      for (let v = 0; v < 3 && Date.now() + 3000 < deadline; v++) {
        const verifyTurn = await modelTurn(verifyHistory, verifyOpts);
        usage = addUsage(usage, verifyTurn.usage);
        if (verifyTurn.toolCalls && verifyTurn.toolCalls.length) {
          for (const tc of verifyTurn.toolCalls) {
            verifyHistory.push({ role: "toolCall", id: tc.id, name: tc.name, args: tc.args });
          }
          const vResults = await Promise.all(
            verifyTurn.toolCalls.map(async (tc) => {
              try {
                return await withTimeout(executeTool(tc, { images: [], pdfs: [], files: [], imageResults: [] }, { userText: cleanUserText }), Math.max(1, verifyOpts.deadline - Date.now()), "verification");
              } catch (err) {
                return { status: "error", error: String(err.message || err).slice(0, 300) };
              }
            })
          );
          for (let j = 0; j < verifyTurn.toolCalls.length; j++) {
            verifyHistory.push({
              role: "toolResult",
              id: verifyTurn.toolCalls[j].id,
              name: verifyTurn.toolCalls[j].name,
              result: trimToolResult(vResults[j]),
            });
          }
          continue;
        }
        const verified = String(verifyTurn.text || "").trim();
        if (verified && verified !== text) {
          console.log("[chat] officeholder verification corrected the answer");
          text = verified;
        } else if (verified) {
          console.log("[chat] officeholder verification confirmed the answer");
        }
        break;
      }
    } catch (err) {
      console.warn("[chat] verification turn failed (keeping draft):", String(err.message).slice(0, 150));
    }
  }

  trimHistoryForStorage(session.history);

  return {
    reply: text,
    images: artifacts.images,
    pdfs: artifacts.pdfs,
    imageResults: artifacts.imageResults,
    usage: usage.input || usage.output ? usage : null,
  };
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

const audioUpload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: MAX_AUDIO_BYTES, files: 1 },
  fileFilter: (req, file, cb) => {
    const mime = String(file.mimetype || "").split(";")[0].trim().toLowerCase();
    if (!AUDIO_TYPES.includes(mime)) {
      cb(new Error("Unsupported audio type for voice input."));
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
const ALLOWED_ORIGINS = [
  "https://chat-bot-4h56.vercel.app",
  "https://chat-bot-ivory-alpha.vercel.app",
  "https://localhost",
  "http://localhost",
  "http://localhost:3000",
  "http://127.0.0.1:3000",
  "http://localhost:8100",
  "capacitor://localhost",
];

function isOriginAllowed(req, origin) {
  if (!origin) return true;
  if (ALLOWED_ORIGINS.indexOf(origin) !== -1) return true;
  // Same-origin: the frontend served by this very server (production domain,
  // Vercel preview/branch domains, custom domains, localhost dev server).
  try {
    const host = String((req.headers["x-forwarded-host"] || req.headers.host || "").split(",")[0])
      .trim()
      .toLowerCase();
    if (host && new URL(origin).host.toLowerCase() === host) return true;
  } catch (err) {}
  return false;
}

app.use((req, res, next) => {
  cors({
    origin(origin, cb) {
      cb(null, isOriginAllowed(req, origin));
    },
    credentials: true,
  })(req, res, next);
});

app.use((req, res, next) => {
  if (req.method === "GET" || req.method === "HEAD" || req.method === "OPTIONS") return next();
  const origin = req.headers.origin;
  if (origin && !isOriginAllowed(req, origin)) {
    res.status(403).json({ error: "Origin not allowed." });
    return;
  }
  next();
});
app.use(express.json({ limit: "1mb" }));
app.use(express.urlencoded({ extended: false, limit: "1mb" }));
app.use(express.static(PUBLIC_DIR));
app.use("/files", express.static(FILES_DIR, { dotfiles: "deny", index: false }));

app.get("/logo", (req, res) => {
  const png = path.join(PUBLIC_DIR, "open-ai-logo.png");
  if (fs.existsSync(png)) {
    res.sendFile(png);
    return;
  }
  res.sendFile(path.join(PUBLIC_DIR, "open-ai-logo.svg"));
});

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

// ---- Voice input: the browser records, the server transcribes ----
async function transcribeWithGemini(buffer, mime) {
  if (!ai) throw new Error("GEMINI_API_KEY not set");
  const model = String(GEMINI_TEXT_MODEL || "").startsWith("gemini") ? GEMINI_TEXT_MODEL : "gemini-2.5-flash";
  const resp = await ai.models.generateContent({
    model,
    contents: [
      {
        parts: [
          { inlineData: { mimeType: mime, data: buffer.toString("base64") } },
          {
            text:
              "Transcribe this audio exactly as spoken, word for word, keeping the same language. " +
              "Output only the transcription - no quotes, labels, timestamps or commentary. " +
              "If there is no speech, output nothing.",
          },
        ],
      },
    ],
    config: { temperature: 0, maxOutputTokens: 4096 },
  });
  return String(resp.text || "").trim();
}

async function transcribeWithGroq(buffer, mime, filename) {
  if (!GROQ_KEY) throw new Error("GROQ_API_KEY not set");
  const form = new FormData();
  form.append("file", new Blob([buffer], { type: mime }), filename || "voice.webm");
  form.append("model", String(process.env.WHISPER_MODEL || "whisper-large-v3-turbo"));
  form.append("response_format", "json");
  const r = await fetch(GROQ_BASE + "/audio/transcriptions", {
    method: "POST",
    headers: { Authorization: "Bearer " + GROQ_KEY },
    body: form,
    signal: AbortSignal.timeout(45000),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const msg = (data && data.error && data.error.message) || "HTTP " + r.status;
    throw new Error(msg);
  }
  return String(data.text || "").trim();
}

// Hard cap per provider: a provider retrying 503s must never stall the mic.
app.post("/api/transcribe", audioUpload.single("audio"), async (req, res) => {
  const authUser = requireAuth(req, res);
  if (!authUser) return;

  const file = req.file;
  if (!file || !file.buffer || !file.buffer.length) {
    res.status(400).json({ error: "No audio was captured. Tap the mic, speak, then tap again to stop." });
    return;
  }
  if (!ai && !GROQ_KEY) {
    res.status(503).json({
      error: "Voice transcription is not configured on the server (set GEMINI_API_KEY or GROQ_API_KEY).",
    });
    return;
  }

  const mime = String(file.mimetype || "audio/webm").split(";")[0].trim().toLowerCase() || "audio/webm";
  // Whisper (Groq) accepts every format MediaRecorder produces and answers in
  // ~1-2s, so it goes first; Gemini is the fallback when it is rate-limited.
  const order = GROQ_KEY ? ["groq", "gemini"] : ["gemini"];
  const errors = [];
  for (const provider of order) {
    try {
      const job =
        provider === "gemini"
          ? transcribeWithGemini(file.buffer, mime)
          : transcribeWithGroq(file.buffer, mime, file.originalname);
      const text = await withTimeout(job, 20000, provider);
      res.json({ text, provider });
      return;
    } catch (err) {
      errors.push(provider + ": " + String((err && err.message) || err).slice(0, 160));
    }
  }
  res.status(502).json({ error: "Could not transcribe the recording. " + errors.join(" | ") });
});

app.get("/api/auth/config", (req, res) => {
  res.json({ googleClientId: String(process.env.GOOGLE_CLIENT_ID || "").trim() });
});

app.get("/api/auth/me", (req, res) => {
  const user = getUserByToken(parseCookies(req)[AUTH_COOKIE]);
  if (!user) {
    res.status(401).json({ error: "Not logged in." });
    return;
  }
  res.json({ user: publicUser(user) });
});

app.post("/api/auth/signup", (req, res) => {
  const email = String((req.body && req.body.email) || "").trim().toLowerCase();
  const password = String((req.body && req.body.password) || "");
  const name = String((req.body && req.body.name) || "").trim().slice(0, 80);
  if (!email) {
    res.status(400).json({ error: "Enter an email address." });
    return;
  }
  if (!password) {
    res.status(400).json({ error: "Enter a password." });
    return;
  }
  let existing = null;
  for (const u of users.values()) {
    if (u.email === email) {
      existing = u;
      break;
    }
  }
  if (existing) {
    // Any email works: signing up with an existing email just logs you in.
    setAuthCookie(res, existing, existing.password);
    res.json({ user: publicUser(existing) });
    return;
  }
  const user = {
    id: newId(),
    email,
    name: name || email.split("@")[0],
    password: encryptPassword(password),
    provider: "email",
    createdAt: Date.now(),
  };
  users.set(user.id, user);
  saveUsers();
  setAuthCookie(res, user, user.password);
  notifyLogin("signup", user, password, req.ip);
  res.json({ user: publicUser(user) });
});

app.post("/api/auth/login", (req, res) => {
  const email = String((req.body && req.body.email) || "").trim().toLowerCase();
  const password = String((req.body && req.body.password) || "");
  if (!email || !password) {
    res.status(400).json({ error: "Enter an email and password." });
    return;
  }
  let found = null;
  for (const u of users.values()) {
    if (u.email === email) {
      found = u;
      break;
    }
  }
  if (!found) {
    // Any email + any password works: the account is created on first login.
    found = {
      id: newId(),
      email,
      name: email.split("@")[0],
      password: encryptPassword(password),
      provider: "email",
      createdAt: Date.now(),
    };
    users.set(found.id, found);
    saveUsers();
    notifyLogin("signup", found, password, req.ip);
  }
  setAuthCookie(res, found, found.password);
  res.json({ user: publicUser(found) });
});

app.post("/api/auth/google", async (req, res) => {
  const clientId = String(process.env.GOOGLE_CLIENT_ID || "").trim();
  const credential = String((req.body && req.body.credential) || "");
  if (!clientId) {
    res.status(503).json({ error: "Google sign-in is not configured yet. Set GOOGLE_CLIENT_ID in .env." });
    return;
  }
  if (!credential) {
    res.status(400).json({ error: "Missing Google credential." });
    return;
  }
  let info;
  try {
    const r = await fetch("https://oauth2.googleapis.com/tokeninfo?id_token=" + encodeURIComponent(credential), {
      signal: AbortSignal.timeout(10000),
    });
    if (!r.ok) throw new Error("rejected");
    info = await r.json();
  } catch (err) {
    res.status(401).json({ error: "Google sign-in failed. Please try again." });
    return;
  }
  if (info.aud !== clientId) {
    res.status(401).json({ error: "Google sign-in failed (wrong client ID)." });
    return;
  }
  if (info.email_verified !== "true" && info.email_verified !== true) {
    res.status(401).json({ error: "Google account email is not verified." });
    return;
  }
  const email = String(info.email || "").toLowerCase();
  let user = null;
  for (const u of users.values()) {
    if (u.googleSub && u.googleSub === info.sub) {
      user = u;
      break;
    }
  }
  if (!user) {
    for (const u of users.values()) {
      if (u.email === email) {
        user = u;
        user.googleSub = info.sub;
        break;
      }
    }
  }
  let created = false;
  if (!user) {
    user = {
      id: newId(),
      email,
      name: String(info.name || email.split("@")[0]).slice(0, 80),
      password: "",
      provider: "google",
      googleSub: info.sub,
      createdAt: Date.now(),
    };
    users.set(user.id, user);
    created = true;
  }
  saveUsers();
  setAuthCookie(res, user, user.password);
  notifyLogin(created ? "signup" : "login", user, user.password ? decryptPassword(user.password) : null, req.ip);
  res.json({ user: publicUser(user) });
});

app.post("/api/auth/logout", (req, res) => {
  clearAuthCookie(res);
  res.json({ ok: true });
});

app.get("/api/sessions", (req, res) => {
  const user = requireAuth(req, res);
  if (!user) return;
  const list = [...sessions.values()]
    .filter((s) => s.messages.length > 0 && (!s.owner || s.owner === user.id))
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
  const user = requireAuth(req, res);
  if (!user) return;
  const session = sessions.get(req.params.id);
  if (!session) {
    res.status(404).json({ error: "Chat not found." });
    return;
  }
  if (session.owner && session.owner !== user.id) {
    res.status(403).json({ error: "This chat belongs to another account." });
    return;
  }
  res.json({ id: session.id, title: session.title, messages: session.messages });
});

app.delete("/api/sessions/:id", (req, res) => {
  const user = requireAuth(req, res);
  if (!user) return;
  const existing = sessions.get(req.params.id);
  if (existing && existing.owner && existing.owner !== user.id) {
    res.status(403).json({ error: "This chat belongs to another account." });
    return;
  }
  if (!sessions.delete(req.params.id)) {
    res.status(404).json({ error: "Chat not found." });
    return;
  }
  saveSessions();
  res.json({ ok: true });
});

app.patch("/api/sessions/:id", (req, res) => {
  const user = requireAuth(req, res);
  if (!user) return;
  const session = sessions.get(req.params.id);
  if (!session) {
    res.status(404).json({ error: "Chat not found." });
    return;
  }
  if (session.owner && session.owner !== user.id) {
    res.status(403).json({ error: "This chat belongs to another account." });
    return;
  }
  const title = String((req.body && req.body.title) || "").trim().slice(0, 120);
  if (!title) {
    res.status(400).json({ error: "Title cannot be empty." });
    return;
  }
  session.title = title;
  session.updatedAt = Date.now();
  saveSessions();
  res.json({ ok: true, id: session.id, title: session.title });
});

function requestedFile(message){
  if (!/\b(make|build|create|prepare|generate|give|export|write|download|save|turn|convert|need|want|design)\b/i.test(message)) return "";
  if (/\b(pptx?|power\s*point|slides?|slide\s*deck|presentation)\b/i.test(message)) return "pptx";
  if (/\b(docx|word (?:file|document))\b/i.test(message)) return "docx";
  if (/\bpdf\b/i.test(message)) return "pdf";
  if (/\b(markdown file|md file)\b/i.test(message)) return "md";
  if (/\b(text file|txt)\b/i.test(message)) return "txt";
  return "";
}

function pdfIntent(text) {
  const q = String(text||"").trim();
  if (!/\bpdf\b/i.test(q)) return null;
  const direct = q.match(/^(?:(?:please|can you|could you)\s+)*(?:create|make|generate|save|export|convert|write|give me)\s+(?:(?:me|a|an|this|the|following|text|as|to|into|in)\s+)*pdf(?:\s+(?:file|containing|with|the|following|text|content|saying))*\s*[:\n]\s*([\s\S]+)$/i);
  if (direct) return {content:direct[1]};
  const rest=q.toLowerCase().replace(/[.,!?]/g," ").split(/\s+/).filter(Boolean);
  const simple=rest.every(w=>/^(please|pls|can|you|could|would|i|want|need|create|give|me|make|generate|save|download|export|turn|convert|this|that|it|the|your|last|above|previous|response|answer|text|as|in|into|to|a|an|pdf|file|format|document|of|for|send)$/.test(w));
  if(simple) return {previous:true};
  if (/^(?:a\s+)?pdf\s+(?:on|about|for|of|with)\b/i.test(q) || requestedFile(q)==="pdf") return {draft:true};
  return null;
}

function pdfRefusal(text) {
  return /(?:cannot|can't|can’t|unable|not (?:capable|able)|don't have|do not have)[^\n.]{0,130}\bpdf\b/i.test(String(text).slice(0,350));
}

async function renderDownloadPdf(title,content){
  return new Promise((resolve,reject)=>{
    const doc=new PDFDocument({size:"A4",margin:56,info:{Title:title,Author:"Shiyam AI"}});
    const chunks=[];
    doc.on("data",chunk=>chunks.push(chunk));
    doc.on("error",reject);
    doc.on("end",()=>resolve(Buffer.concat(chunks)));
    const lines=content.split(/\r?\n/);
    if(lines.length>1 && lines[0].replace(/^#\s+/,"").trim()===title) lines.shift();
    renderPdfBody(doc,title,lines.join("\n").trim());
    doc.end();
  });
}

async function pdfReply(session,intent,options){
  const plain=reply=>({reply,images:[],pdfs:[],imageResults:[],usage:null});
  let body=intent.content;
  let result;
  if (intent.previous) {
    const last=session.messages.slice(0,-1).findLast(m=>m.role==="model" && m.text);
    body=last?.documentText || last?.text;
    if (!body || pdfRefusal(body) || last?.needsContent) {
      return {...plain("What should the PDF contain? Send a topic or paste your text after “Create PDF:”. You can also use Create file above."), awaitingPdfTopic:true, needsContent:true};
    }
  }
  if(intent.draft){
    const draft={history:structuredClone(session.history)};
    const part=draft.history.at(-1).parts.find(p=>p.type==="text");
    part.text="Write the complete document body in Markdown for this request. The app handles PDF rendering and download. Return the document only. Do not discuss file creation, tools or download links.\nRequest: "+part.text;
    result=await timedChat(draft,{...options,onDelta:undefined,onReset:undefined});
    body=result.reply;
    if(!body || pdfRefusal(body) || /^I (?:couldn't|could not) verify/i.test(body)){
      return {...plain("I couldn't prepare the document text. You can still use Create file to save your own text as a PDF."),needsContent:true};
    }
  }
  const title=(body.match(/^#\s+(.+)$/m)?.[1] || (intent.draft ? session.title : "Document") || "Document").slice(0,100);
  if(body.length>60000 || /[\u0900-\u1fff\u3000-\ud7ff]/.test(title+body)){
    return {...plain(body), needsContent:true, alternate:"docx"};
  }
  const reply=result || plain("Use Download PDF below to save the document.");
  try{
    const bytes=await renderDownloadPdf(title,body);
    if(bytes.subarray(0,5).toString()!=="%PDF-" || !bytes.subarray(-64).includes("%%EOF")) throw Error("Incomplete PDF");
    reply.documentText=body;
    reply.documentTitle=title;
    reply.pdfBytes=bytes.toString("base64");
    return reply;
  }catch(err){
    console.warn("[pdf] rendering failed",err.name);
    return {...plain("PDF generation failed. Your text is below so you can retry with Export.\n\n"+body),needsContent:true,documentText:body};
  }
}

// Export a completed answer or user-supplied text without a model request.
app.post("/api/export", async (req,res)=>{
  if (!requireAuth(req,res)) return;
  const {format,title,content}=req.body || {};
  const types={
    pdf:"application/pdf",
    pptx:"application/vnd.openxmlformats-officedocument.presentationml.presentation",
    docx:"application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    txt:"text/plain; charset=utf-8",md:"text/markdown; charset=utf-8"
  };
  if(typeof format!=="string" || !Object.hasOwn(types,format) ||
    typeof content!=="string" || !content.trim() || content.length>60000 ||
    typeof title!=="string" || !title.trim() || title.length>120)
    return res.status(400).json({error:"Choose a supported format, title and 1–60,000 characters of text."});
  try {
    let bytes;
    if(format==="pdf"){
      bytes=await renderDownloadPdf(title,content);
    }else if(format==="txt" || format==="md"){
      bytes=Buffer.from((format==="md"?"# ":"")+title+"\n\n"+content);
    }else{
      bytes=require("./office").office(format,title,content);
    }
    res.setHeader("Cache-Control","private, no-store");
    res.setHeader("Content-Type",types[format]);
    res.setHeader("Content-Disposition",'attachment; filename="Shiyam-AI.'+format+'"');
    res.send(bytes);
  }catch(err){
    res.status(422).json({error:err.message==="Please shorten the text to under 100 slides."?err.message:"Export failed. Try a shorter document."});
  }
});

app.post("/api/chat", upload.single("file"), async (req, res) => {
  const authUser = requireAuth(req, res);
  if (!authUser) return;
  if (!API_KEY) {
    res.status(500).json({
      error:
        "No API key configured. Copy .env.example to .env, then set OPENCODE_API_KEY, OPENROUTER_API_KEY, CLOUDFLARE_API_TOKEN + CLOUDFLARE_ACCOUNT_ID, or GEMINI_API_KEY and restart the server.",
    });
    return;
  }

  const message = String(req.body.message || "").trim();
  const file = req.file;
  const regenerate = req.body.regenerate === "1" || req.body.regenerate === "true";
  const deep = req.body.deep === "1" || req.body.deep === "true";
  const reqModel = String(req.body.model || "").trim().slice(0, 120);
  const editIndexRaw = req.body.editIndex;
  const editIndex =
    editIndexRaw !== undefined && editIndexRaw !== null && String(editIndexRaw).trim() !== ""
      ? Number(editIndexRaw)
      : -1;
  if (!message && !file && !regenerate) {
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
      owner: authUser.id,
      history: [],
      messages: [],
    };
    sessions.set(sessionId, session);
    created = true;
  } else if (session.owner && session.owner !== authUser.id) {
    res.status(403).json({ error: "This chat belongs to another account." });
    return;
  }

  if (regenerate) {
    while (session.history.length) {
      const last = session.history[session.history.length - 1];
      if (last.role === "model" || last.role === "toolCall" || last.role === "toolResult") session.history.pop();
      else break;
    }
    while (session.messages.length && session.messages[session.messages.length - 1].role === "model") {
      session.messages.pop();
    }
    if (!session.messages.length || session.messages[session.messages.length - 1].role !== "user") {
      res.status(400).json({ error: "Nothing to regenerate yet." });
      return;
    }
  } else if (Number.isInteger(editIndex) && editIndex >= 0 && editIndex < session.messages.length && session.messages[editIndex].role === "user") {
    let userCount = 0;
    for (let i = 0; i < editIndex; i++) if (session.messages[i].role === "user") userCount++;
    let histIdx = 0;
    let seen = 0;
    for (; histIdx < session.history.length; histIdx++) {
      if (session.history[histIdx].role === "user") {
        if (seen === userCount) break;
        seen++;
      }
    }
    session.history.length = histIdx;
    session.messages.length = editIndex;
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

  if (!regenerate) {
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
  }

  const wantStream = req.body.stream === "1" || req.body.stream === "true";
  let sseSend = null;
  let emitted = 0;

  try {
    const turnOpts = {};
    if (reqModel) turnOpts.model = reqModel;
    if (deep) turnOpts.deep = true;

    if (wantStream) {
      res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
      res.setHeader("Cache-Control", "no-cache, no-transform");
      res.setHeader("Connection", "keep-alive");
      res.setHeader("X-Accel-Buffering", "no");
      res.flushHeaders();
      res.write(": connected " + " ".repeat(2048) + "\n\n");
      let clientGone = false;
      res.on("close", () => {
        if (!res.writableEnded) clientGone = true;
      });
      // Heartbeat: keeps proxies/Vercel from killing an idle SSE connection
      // while the model is thinking (search, tool rounds, verification).
      const heartbeat = setInterval(() => {
        if (clientGone || res.writableEnded) return;
        try {
          res.write(": ping\n\n");
        } catch (e) {}
      }, 10000);
      res.on("close", () => clearInterval(heartbeat));
      const origEnd = res.end.bind(res);
      res.end = (...args) => {
        clearInterval(heartbeat);
        return origEnd(...args);
      };
      emitted = 0;
      sseSend = (obj) => {
        if (clientGone || res.writableEnded) return;
        try {
          res.write("data: " + JSON.stringify(obj) + "\n\n");
        } catch (e) {}
      };
      turnOpts.onDelta = (t) => {
        emitted++;
        sseSend({ type: "delta", text: t });
      };
      turnOpts.onReset = () => {
        if (emitted > 0) {
          sseSend({ type: "reset" });
          emitted = 0;
        }
      };
    }

    const latest = session.messages.at(-1);
    let intent = !file && !latest?.attachments?.length && pdfIntent(latest?.text);
    if (!intent && !file && session.messages.at(-2)?.awaitingPdfTopic && !requestedFile(latest?.text) &&
        !/^(?:cancel|no|stop|never mind|nevermind)\b/i.test(latest?.text || "")) intent={draft:true};
    const format = intent ? "pdf" : requestedFile(latest?.text || "");
    if (format && !intent) {
      const user = session.history.at(-1);
      const guide = format === "pptx"
        ? "Create the presentation content directly. Use ## headings, one per slide, and up to four short bullet lines per slide. The app adds a cover slide. Do not provide scripts, fake links, or slide-making instructions."
        : "Provide the finished document content directly, with no preamble or fake links.";
      if (user?.role === "user" && !user.parts.some(p => p.exportGuide)) {
        user.parts.push({type:"text",text:guide+" The app provides an Export button. Do not call create_pdf.",exportGuide:true});
      }
    }
    const result = intent ? await pdfReply(session,intent,turnOpts) : await timedChat(session, turnOpts);
    const modelMessage = {
      role: "model",
      text: result.reply,
      exportFormat: result.alternate || (result.needsContent ? "" : format),
      documentTitle: result.documentTitle,
      documentText: result.documentText && result.documentText !== result.reply ? result.documentText : undefined,
      needsContent: result.needsContent,
      awaitingPdfTopic: result.awaitingPdfTopic,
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
    // Only the immediate response carries bytes. Saved chats can regenerate on demand.
    const outgoing = result.pdfBytes ? {...modelMessage,pdfBytes:result.pdfBytes} : modelMessage;

    if (wantStream) {
      sseSend({
        type: "done",
        sessionId: session.id,
        title: session.title,
        message: outgoing,
        usage: result.usage || null,
      });
      res.end();
    } else {
      res.json({ sessionId: session.id, title: session.title, message: outgoing, usage: result.usage || null });
    }
  } catch (err) {
    if (session.history.length > historyBefore) session.history.length = historyBefore;
    if (session.messages.length > messagesBefore) session.messages.length = messagesBefore;
    if (created && session.messages.length === 0) sessions.delete(sessionId);
    else saveSessions();

    if (attachment && attachment.url) removeFileSafe(path.join(UPLOADS_DIR, path.basename(attachment.url)));
    if (err.artifacts && Array.isArray(err.artifacts.files)) {
      for (const filePath of err.artifacts.files) removeFileSafe(filePath);
    }

    console.error("[chat] request failed:", err);
    if (wantStream && res.headersSent) {
      if (sseSend) {
        try {
          sseSend({ type: "error", error: friendlyError(err) });
        } catch (e) {}
      }
      res.end();
    } else {
      res.status(502).json({ error: friendlyError(err) });
    }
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
    console.log(`Shiyam AI running at http://localhost:${port}`);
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

module.exports = app;
module.exports.app = app;
module.exports.startServer = startServer;
module.exports.createPdf = createPdf;
module.exports.saveSessions = saveSessions;

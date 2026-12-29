interface Env {
  AI: Ai;
  RATE_LIMITER: DurableObjectNamespace<RateLimiter>;
  INGESTION_QUEUE: Queue<IngestionJob>;
  GATEWAY_SHARED_SECRET: string;
  INGESTION_CALLBACK_SECRET?: string;
  INGESTION_CALLBACK_URL?: string;
  EMBEDDING_MODEL?: string;
  GENERATION_MODEL?: string;
  RERANKER_MODEL?: string;
}

interface IngestionJob {
  job_id: string;
  sermon_id: number;
  sermon_code: string;
  paragraph_ids: (number | string)[];
  processing_status: "queued" | "processing" | "completed" | "failed";
  created_at?: string;
}

const json = (body: unknown, status = 200) => Response.json(body, { status, headers: { "Cache-Control": "no-store" } });
const MAX_TEXTS = 100;
const MAX_TEXT_CHARS = 2000; // conservative bound for BGE's 512-token input limit

function authorized(request: Request, env: Env): boolean {
  const supplied = request.headers.get("Authorization")?.replace(/^Bearer\s+/i, "") ?? "";
  const expected = env.GATEWAY_SHARED_SECRET ?? "";
  if (!supplied || !expected || supplied.length !== expected.length) return false;
  let mismatch = 0;
  for (let i = 0; i < expected.length; i++) mismatch |= supplied.charCodeAt(i) ^ expected.charCodeAt(i);
  return mismatch === 0;
}

async function limit(request: Request, env: Env): Promise<boolean> {
  const ip = request.headers.get("CF-Connecting-IP") ?? "unknown";
  const id = env.RATE_LIMITER.idFromName(ip);
  const response = await env.RATE_LIMITER.get(id).fetch("https://rate-limit/check", { method: "POST" });
  return response.ok;
}

function validTexts(value: unknown): value is string[] {
  return Array.isArray(value) && value.length > 0 && value.length <= MAX_TEXTS && value.every((x) => typeof x === "string" && x.trim().length > 0 && x.length <= MAX_TEXT_CHARS);
}

async function embeddings(request: Request, env: Env, batch: boolean): Promise<Response> {
  const body = await request.json() as { texts?: unknown; text?: unknown; ids?: unknown; task_type?: unknown };
  const texts = batch ? body.texts : (Array.isArray(body.texts) ? body.texts : [body.text]);
  if (!validTexts(texts)) return json({ error: "texts must contain 1-100 non-empty strings (max 2000 chars each)" }, 400);
  if (body.ids !== undefined && (!Array.isArray(body.ids) || body.ids.length !== texts.length)) return json({ error: "ids length must match texts" }, 400);
  // BGE Base accepts up to 512 tokens per input. The gateway keeps full source text in Supabase.
  const output = await env.AI.run(env.EMBEDDING_MODEL ?? "@cf/baai/bge-base-en-v1.5", { text: texts });
  const vectors = (output as { data?: number[][] }).data;
  if (!Array.isArray(vectors) || vectors.length !== texts.length || vectors.some((v) => !Array.isArray(v) || v.length !== 768)) {
    return json({ error: "embedding provider returned invalid dimensions" }, 502);
  }
  const inputTokens = texts.reduce((sum, text) => sum + Math.max(1, Math.ceil(text.length / 4)), 0);
  return json({ model: env.EMBEDDING_MODEL ?? "@cf/baai/bge-base-en-v1.5", dimension: 768, embeddings: vectors, ids: body.ids ?? texts.map((_, i) => String(i)), input_tokens: inputTokens, estimated_cost_usd: inputTokens * 0.0666 / 1_000_000 });
}

async function generate(request: Request, env: Env): Promise<Response> {
  const body = await request.json() as { question?: unknown; passages?: unknown };
  if (typeof body.question !== "string" || !body.question.trim() || body.question.length > 12000 || !Array.isArray(body.passages) || body.passages.length < 1 || body.passages.length > 20) return json({ error: "question and 1-20 passages are required" }, 400);
  const passages = body.passages as { id?: string | number; text?: string; sermon_code?: string; page_number?: number; paragraph_number?: number }[];
  if (passages.some((p) => typeof p?.text !== "string" || p.text.length > 12000)) return json({ error: "each passage must include text (max 12000 chars)" }, 400);
  if (passages.reduce((sum, passage) => sum + (passage.text?.length ?? 0), body.question.length) > 60000) return json({ error: "combined question and passages exceed the 60k character context budget" }, 400);
  const source = passages.map((p, i) => `[${i + 1}] passage_id=${p.id ?? i}; ${p.sermon_code ?? "Unknown sermon"}, page ${p.page_number ?? "?"}, paragraph ${p.paragraph_number ?? "?"}\n${p.text}`).join("\n\n");
  const result = await env.AI.run(env.GENERATION_MODEL ?? "@cf/meta/llama-3.3-70b-instruct-fp8-fast", {
    messages: [
      { role: "system", content: "Answer only from the supplied sermon passages. If they do not support an answer, say so. Return valid JSON with keys answer (string), citations (array of {sermon_code,page_number,paragraph_number,passage_id}), and supported (boolean). Cite only supplied passages." },
      { role: "user", content: `Question: ${body.question}\n\nPassages:\n${source}` },
    ], response_format: { type: "json_object" }, max_tokens: 1400,
  });
  const usage = typeof result === "object" && result && "usage" in result ? (result as { usage: unknown }).usage : null;
  console.log(JSON.stringify({ event: "generation_usage", model: env.GENERATION_MODEL ?? "@cf/meta/llama-3.3-70b-instruct-fp8-fast", usage }));
  const text = typeof result === "object" && result && "response" in result ? String((result as { response: unknown }).response) : JSON.stringify(result);
  try {
    const structured = JSON.parse(text);
    if (typeof structured.answer !== "string" || !Array.isArray(structured.citations)) throw new Error("shape");
    const validCitations = new Set(passages.map((p) => JSON.stringify([String(p.id ?? ""), String(p.sermon_code ?? ""), p.page_number ?? null, p.paragraph_number ?? null])));
    const grounded = structured.citations.every((citation: { passage_id?: unknown; sermon_code?: unknown; page_number?: unknown; paragraph_number?: unknown }) =>
      validCitations.has(JSON.stringify([String(citation.passage_id ?? ""), String(citation.sermon_code ?? ""), citation.page_number ?? null, citation.paragraph_number ?? null])));
    if (!grounded || structured.citations.length === 0) return json({ model: env.GENERATION_MODEL ?? "@cf/meta/llama-3.3-70b-instruct-fp8-fast", answer: "The supplied passages do not support a verifiable answer with citations.", citations: [], supported: false });
    return json({ model: env.GENERATION_MODEL ?? "@cf/meta/llama-3.3-70b-instruct-fp8-fast", usage, ...structured });
  } catch {
    return json({ error: "generation model returned invalid structured JSON" }, 502);
  }
}

async function rerank(request: Request, env: Env): Promise<Response> {
  const body = await request.json() as { query?: unknown; passages?: unknown };
  if (typeof body.query !== "string" || !body.query.trim() || !Array.isArray(body.passages) || body.passages.length < 1 || body.passages.length > 100 || body.passages.some((p) => typeof p?.text !== "string")) return json({ error: "query and 1-100 passages are required" }, 400);
  const contexts = (body.passages as { text: string }[]).map((p) => ({ text: p.text.slice(0, MAX_TEXT_CHARS) }));
  const result = await env.AI.run(env.RERANKER_MODEL ?? "@cf/baai/bge-reranker-base", { query: body.query, contexts });
  const ranked = (result as { response?: unknown }).response ?? (result as { data?: unknown }).data ?? result;
  return json({ model: env.RERANKER_MODEL ?? "@cf/baai/bge-reranker-base", results: ranked });
}

export class RateLimiter {
  constructor(private readonly state: DurableObjectState) { void this.state; }
  async fetch(): Promise<Response> {
    const now = Date.now();
    const current = await this.state.storage.get<{ count: number; windowStart: number }>("window");
    const window = !current || now - current.windowStart >= 60_000 ? { count: 0, windowStart: now } : current;
    window.count++;
    await this.state.storage.put("window", window);
    return new Response(null, { status: window.count <= 300 ? 204 : 429, headers: { "Retry-After": "60" } });
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const started = Date.now();
    try {
      if (url.pathname === "/api/health" && request.method === "GET") return json({ status: "ok", provider: "cloudflare-workers-ai" });
      if (request.method !== "POST" || !["/api/embeddings", "/api/embeddings/batch", "/api/generate", "/api/rerank", "/api/ingestion/jobs"].includes(url.pathname)) return json({ error: "not_found" }, 404);
      if (!authorized(request, env)) return json({ error: "unauthorized" }, 401);
      if (!(await limit(request, env))) return json({ error: "rate_limited" }, 429);
      if (url.pathname === "/api/embeddings") return await embeddings(request, env, false);
      if (url.pathname === "/api/embeddings/batch") return await embeddings(request, env, true);
      if (url.pathname === "/api/generate") return await generate(request, env);
      if (url.pathname === "/api/rerank") return await rerank(request, env);
      const job = await request.json() as IngestionJob;
      if (!job.job_id || !job.sermon_code || !Array.isArray(job.paragraph_ids) || job.paragraph_ids.length > 1000 || !Number.isInteger(job.sermon_id)) return json({ error: "invalid ingestion job" }, 400);
      job.processing_status = "queued";
      job.created_at = new Date().toISOString();
      await env.INGESTION_QUEUE.send(job, { contentType: "json" });
      return json({ job_id: job.job_id, processing_status: job.processing_status }, 202);
    } catch (error) {
      console.error(JSON.stringify({ event: "gateway_error", path: url.pathname, latency_ms: Date.now() - started, error: String(error) }));
      return json({ error: "provider_error", request_id: crypto.randomUUID() }, 502);
    } finally {
      console.log(JSON.stringify({ event: "ai_gateway_request", path: url.pathname, latency_ms: Date.now() - started }));
    }
  },
  async queue(batch: MessageBatch<IngestionJob>, env: Env): Promise<void> {
    for (const message of batch.messages) {
      const job = message.body;
      try {
        if (!env.INGESTION_CALLBACK_URL) throw new Error("INGESTION_CALLBACK_URL is not configured");
        const response = await fetch(env.INGESTION_CALLBACK_URL, { method: "POST", headers: { "Content-Type": "application/json", ...(env.INGESTION_CALLBACK_SECRET ? { Authorization: `Bearer ${env.INGESTION_CALLBACK_SECRET}` } : {}) }, body: JSON.stringify({ ...job, processing_status: "processing" }) });
        if (!response.ok) throw new Error(`Render ingestion callback returned HTTP ${response.status}`);
        message.ack();
      } catch (error) {
        console.error(JSON.stringify({ event: "ingestion_job_error", job_id: job.job_id, error: String(error) }));
        message.retry({ delaySeconds: Math.min(60 * 2 ** Math.min(message.attempts, 5), 3600) });
      }
    }
  },
} satisfies ExportedHandler<Env, IngestionJob>;

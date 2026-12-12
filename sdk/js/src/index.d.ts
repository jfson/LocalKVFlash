export interface ChatMessage {
  role: "system" | "developer" | "user" | "assistant" | string;
  content: string;
}

export interface ChatRequest {
  messages: ChatMessage[];
  model?: string;
  max_tokens?: number;
  temperature?: number;
  top_p?: number;
  session_id?: string;
}

export interface LKVFTelemetry {
  session_id: string;
  restore_source: "ram" | "ssd" | "miss";
  matched_tokens: number;
  prefill_tokens: number;
  ttft_seconds: number;
  decode_tps: number;
  bytes_read?: number;
  accelerator?: string;
  avg_tokens_per_step?: number;
}

export interface ChatCompletionResponse {
  id: string;
  object: string;
  created: number;
  model: string;
  choices: Array<{
    index: number;
    message: { role: string; content: string };
    finish_reason: string | null;
  }>;
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
  lkvf?: LKVFTelemetry;
}

export class LocalKVFlashClient {
  baseUrl: string;
  apiKey: string;

  constructor(baseUrl?: string, apiKey?: string);
  health(): Promise<Record<string, unknown>>;
  ready(): Promise<{ ready: boolean; state: string; model: string }>;
  status(): Promise<Record<string, unknown>>;
  models(): Promise<{ models: Array<Record<string, unknown>>; draft_models: Array<Record<string, unknown>> }>;
  scanModels(): Promise<Record<string, unknown>>;
  importModel(modelPath: string): Promise<Record<string, unknown>>;
  loadModel(modelPath: string, draftPath?: string): Promise<Record<string, unknown>>;
  ejectModel(): Promise<Record<string, unknown>>;
  pause(): Promise<Record<string, unknown>>;
  resume(): Promise<Record<string, unknown>>;
  abort(): Promise<{ aborted: boolean }>;
  accelerators(): Promise<{ active: Record<string, unknown>; models: Array<Record<string, unknown>> }>;
  toggleAccelerator(enabled: boolean): Promise<{ enabled: boolean; accelerator: Record<string, unknown> }>;
  sessions(): Promise<Array<Record<string, unknown>>>;
  pinSession(sessionId: string, pinned?: boolean): Promise<{ session_id: string; pinned: boolean }>;
  deleteSession(sessionId: string): Promise<{ session_id: string; deleted: boolean }>;
  pruneCache(compact?: boolean): Promise<{ pruned_bytes: number; compacted_slabs: number; compacted_bytes: number }>;
  events(): Promise<Array<Record<string, unknown>>>;
  clearEvents(): Promise<{ cleared: number }>;
  disks(): Promise<Array<Record<string, unknown>>>;
  updateQuota(quota: string): Promise<Record<string, unknown>>;
  updateLifecycle(lifecycle: "ephemeral" | "pin_only" | "persistent"): Promise<{ lifecycle: string }>;
  quickBench(): Promise<Record<string, unknown>>;
  chat(req: ChatRequest): Promise<ChatCompletionResponse>;
  chatStream(req: ChatRequest): AsyncGenerator<Record<string, unknown>, void, unknown>;
}

export default LocalKVFlashClient;

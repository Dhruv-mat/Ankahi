// Typed client for the Ankahi backend (AGENTS.md section 5).

export type Lang = "hi" | "en" | "ta";
export type Mode = "local" | "fallback";

export interface Timing { stage: string; ms: number }
export interface Hypothesis { text: string; score: number; rank: number; word_conf?: [string, number][] | null; compression_ratio?: number | null }
export interface ASRResult { lang: Lang; hypotheses: Hypothesis[]; model_id: string; adapter_id: string | null; timing: Timing;
  no_speech?: boolean; reliable?: boolean; reject_reason?: string | null; no_speech_prob?: number | null }
export interface Correction {
  sentence: string; confidence: number; mode: "select" | "edit" | "fallback_top1";
  source_rank: number | null; needs_confirm: boolean; backend: "ollama" | "sarvam" | "openai" | "skip" | "none"; timing: Timing;
  no_speech?: boolean; // hallucination guard: nothing intelligible, sentence is "" (show "Didn't catch that")
}
export interface SpeakResult {
  wav_b64: string; sample_rate: number; engine: "xtts_v2" | "indicf5" | "sarvam_stock";
  voice_id: string | null; synthetic: true; timing: Timing; mock?: boolean; mode?: Mode; timings?: Timing[];
}
export type Tier = "asr" | "phrasebank+correct" | "correct" | "none";
export interface MatchHit { phrase_id: string; text: string; score: number; audio?: number | null; visual?: number | null; w_v?: number; q_a?: number; r_v?: number; match_ms?: number }
export interface UtteranceResponse {
  tier?: Tier; match?: MatchHit[];
  asr: ASRResult; correction: Correction; candidates?: string[]; speech: SpeakResult | null; timings: Timing[];
  mode: Mode; mock: boolean; mocked: Record<string, boolean>; speech_status: string; voice_id: string | null;
}
export interface Health {
  status: string; mode: Mode; models_loaded: Record<string, unknown>; mock: boolean;
  mocked: Record<string, boolean>; tts_available: boolean; warmup: string;
}
export interface ConsentRecord {
  user_id: string; voice_owner_name: string; speaker_is_user: boolean; purpose: string;
  granted_at: string; revoked_at?: string | null;
  consent_given_by: "self" | "voice_owner" | "guardian"; relationship?: string | null;
}
export interface VoiceInfo { voice_id: string; label?: string | null; voice_owner_name?: string | null; speaker_is_user?: boolean }

const env = import.meta.env;
export const PRIMARY_BASE: string = (env.VITE_API_BASE || (env.DEV ? "http://localhost:8000" : window.location.origin)).replace(/\/$/, "");
// Cloud fallback = Vercel serverless functions on the page origin (/api/fallback/*), which call Sarvam.
export const CLOUD_BASE: string = window.location.origin;

// Shared API token (ANKAHI_API_TOKEN on the server). Typed into the page once and
// kept in localStorage; never baked into the public bundle.
export const TOKEN_KEY = "ankahi.token";
const authHeaders = (): Record<string, string> => {
  const t = localStorage.getItem(TOKEN_KEY);
  return t ? { Authorization: `Bearer ${t}` } : {};
};

export class Api {
  constructor(public base: string, public mode: Mode, public cloud = false) {}

  private url(path: string): string {
    if (this.cloud) return `${this.base}/api/fallback${path}`;
    const q = this.mode === "fallback" ? "?mode=fallback" : "";
    return `${this.base}/api/v1${path}${q}`;
  }

  private async json<T>(res: Response): Promise<T> {
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = JSON.stringify((await res.json()).detail ?? detail); } catch { /* not json */ }
      throw new Error(`HTTP ${res.status}: ${detail}`);
    }
    return res.json() as Promise<T>;
  }

  async health(timeoutMs = 3000): Promise<Health> {
    const res = await fetch(this.url("/health"), { signal: AbortSignal.timeout(timeoutMs) });
    return this.json<Health>(res);
  }

  async utterance(audio: Blob, lang: Lang, userId: string, history: string[], vocab: string[], video?: Blob | null): Promise<UtteranceResponse> {
    const fd = new FormData();
    const ext = audio.type.includes("ogg") ? "ogg" : audio.type.includes("mp4") ? "mp4" : "webm";
    fd.append("audio", audio, `utterance.${ext}`);
    fd.append("lang", lang);
    fd.append("user_id", userId);
    fd.append("history", JSON.stringify(history));
    fd.append("vocab", JSON.stringify(vocab));
    if (video && video.size > 0 && !this.cloud) fd.append("video", video, `take.${video.type.includes("mp4") ? "mp4" : "webm"}`);
    return this.json(await fetch(this.url("/utterance"), { method: "POST", body: fd, headers: authHeaders() }));
  }

  async speak(text: string, lang: Lang, voiceId: string | null, userId: string): Promise<SpeakResult> {
    return this.json(await fetch(this.url("/speak"), {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ text, lang, voice_id: voiceId, user_id: userId }),
    }));
  }

  async registerVoice(reference: File, refText: string, consent: ConsentRecord): Promise<{ voice_id: string }> {
    const fd = new FormData();
    fd.append("reference", reference, reference.name);
    fd.append("ref_text", refText);
    fd.append("consent", JSON.stringify(consent));
    return this.json(await fetch(this.url("/voices"), { method: "POST", body: fd, headers: authHeaders() }));
  }

  async voiceInfo(voiceId: string): Promise<VoiceInfo> {
    return this.json(await fetch(this.url(`/voices/${encodeURIComponent(voiceId)}`), { headers: authHeaders() }));
  }

  async revokeVoice(voiceId: string): Promise<{ revoked: boolean }> {
    return this.json(await fetch(this.url(`/voices/${encodeURIComponent(voiceId)}`), { method: "DELETE", headers: authHeaders() }));
  }
}

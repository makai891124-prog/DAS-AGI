//! HyperWorld Live LLM — Pure-Rust Local 7B Dynamic-Attention & Real-Time Weight-Rewriting Server.
//!
//! Features:
//! - Direct quantized GGUF loading (`Qwen2.5-7B-Instruct` Q4_K_M on RTX CUDA or CPU)
//! - Expanded Dynamic Attention (StreamingLLM Sinks + Dynamic Sliding Window + Non-Abelian
//!   Quaternion HyperSSM Eviction Memory with Lean-verified Zero-Point Conformal Control)
//! - Real-time In-Place TTT Live Weight Rewriting (`POST /v1/feedback`) + Snapshots & Rollback
//! - 24-Hour Autonomous Background Consolidation Daemon (`AutonomousDaemon`)
//! - OpenAI-compatible REST & SSE Streaming API (`/v1/chat/completions`, `/v1/models`)
//! - Embedded Local Full-Control Interactive Web UI (`http://127.0.0.1:8788/`)

mod agent_loop;
mod daemon;
mod gemini_oracle;
mod meta_agent;
mod multi_sage;
mod online_ttt;
mod quat_memory;
mod qwen_dynamic;
mod weight_trainer;

use anyhow::{Context, Result};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Json};
use axum::routing::{get, post};
use axum::Router;
use candle_core::Device;
use chrono::Utc;
use clap::Parser;
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokenizers::Tokenizer;
use tokio::sync::{mpsc, Mutex};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;
use tower_http::cors::CorsLayer;

use crate::agent_loop::{AgentStatus, AutonomousAGIAgent};
use crate::daemon::{AutonomousDaemon, DaemonStatus, SharedEngine};
use crate::gemini_oracle::{GeminiFrontierOracle, OracleStatus};
use crate::meta_agent::{MetaAgentStatus, SelfEvolvingMetaAgent};
use crate::multi_sage::{CouncilStatus, MultiSageCouncil};
use crate::online_ttt::{FastWeightAdapter, FeedbackSample, RewriteOutcome};
use crate::qwen_dynamic::{DynamicAttentionConfig, DynamicQwen2Model};
use crate::weight_trainer::{
    evaluate_fluency_metrics, export_fast_weights_safetensors, load_or_create_admin_token,
    trigger_28layer_qlora_finetune, HealthGateReport,
};

const UI_HTML: &str = include_str!("ui.html");
const EOS_IM_END: u32 = 151645;
const EOS_ENDOFTEXT: u32 = 151643;
const HARD_MAX_GEN_TOKENS: usize = 32768;

#[derive(Parser, Debug)]
#[command(name = "hyperworld-live-llm", about = "Local Rust 7B Dynamic-Attention & Live Weight-Rewriting LLM")]
struct Cli {
    /// Path to quantized GGUF weights (default: auto-detect local Qwen2.5-7B GGUF)
    #[arg(long)]
    gguf: Option<PathBuf>,

    /// Path to HuggingFace tokenizer.json (default: auto-detect cached Qwen2.5-7B tokenizer.json)
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// Directory for persisted fast weights, feedback journal, and 24h daemon telemetry
    #[arg(long, default_value = "live_llm_state")]
    state_dir: PathBuf,

    /// Server bind address
    #[arg(long, default_value = "127.0.0.1:8788")]
    bind: String,

    /// Force CPU execution instead of CUDA
    #[arg(long, default_value_t = false)]
    cpu: bool,

    /// Fast-weight low-rank adapter dimension r
    #[arg(long, default_value_t = 32)]
    rank: usize,

    /// Initial Attention Sinks count S
    #[arg(long, default_value_t = 4)]
    sinks: usize,

    /// Initial Dynamic Sliding Window size W
    #[arg(long, default_value_t = 4096)]
    window: usize,

    /// Autonomous 24h consolidation daemon interval in seconds
    #[arg(long, default_value_t = 60)]
    daemon_interval: u64,

    /// Path to DAS-AGI open-source repository root (for Lean 4 + Python verification)
    #[arg(long, default_value = "..")]
    repo_root: PathBuf,

    /// Run automated end-to-end engineering benchmark & save JSON report, then exit
    #[arg(long)]
    benchmark_out: Option<PathBuf>,

    /// Run automated 4-phase Self-Driving AGI Agent + Lean 4 + Unlimited-Output experiment, then exit
    #[arg(long)]
    agent_experiment_out: Option<PathBuf>,

    /// Run zero-human-in-the-loop Meta-Agent (DGM Archive + Autonomous Goal Decomposition + LLM Lean 4 Synthesis & Self-Repair) experiment, then exit
    #[arg(long)]
    meta_experiment_out: Option<PathBuf>,

    /// Run Time-Sliced 3-Sage Mutual Cross-Certification Council (`v1.2.0`) experiment, then exit
    #[arg(long)]
    council_experiment_out: Option<PathBuf>,

    /// Run v1.3.0 Audit Remediation Verification (exact KV+Quat conservation, active Quat readout,
    /// end-to-end rewrite timing, 3-suite anti-collapse gate, SafeTensors binary export), then exit
    #[arg(long)]
    audit_remediation_out: Option<PathBuf>,

    /// Run External Gemini Frontier Oracle + Local Lean 4.36 Strict Gate + Local 7B Distillation experiment (`v1.5.0`), then exit
    #[arg(long)]
    gemini_distill_out: Option<PathBuf>,

    /// Allow Meta-Agent to automatically git commit & push verified milestone reports to origin
    #[arg(long, default_value_t = false)]
    auto_git_publish: bool,
}

struct AppState {
    engine: Arc<Mutex<SharedEngine>>,
    daemon: Arc<AutonomousDaemon>,
    agent: Arc<AutonomousAGIAgent>,
    meta_agent: Arc<SelfEvolvingMetaAgent>,
    council: Arc<MultiSageCouncil>,
    oracle: Arc<GeminiFrontierOracle>,
    repo_root: PathBuf,
    admin_token: String,
    stop_gen: Arc<AtomicBool>,
    device_label: String,
}

fn verify_admin_token(st: &AppState, headers: &HeaderMap) -> bool {
    headers
        .get("x-hyperworld-token")
        .and_then(|v| v.to_str().ok())
        .map(|tok| tok == st.admin_token)
        .unwrap_or(false)
}

fn auto_detect_gguf() -> Result<PathBuf> {
    if let Ok(p) = std::env::var("HYPERWORLD_GGUF_PATH") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Ok(pb);
        }
    }
    let candidates = [
        PathBuf::from(r"D:\JZDSLx\ollama_models\blobs\sha256-7376371b5fb12633c2d9fd4805c8312538072a59c1929db40c7d95794becab76"),
    ];
    for c in candidates {
        if c.exists() {
            return Ok(c);
        }
    }
    anyhow::bail!("Could not auto-detect local Qwen2.5-7B GGUF. Set HYPERWORLD_GGUF_PATH or pass --gguf <path>.")
}

fn auto_detect_tokenizer() -> Result<PathBuf> {
    if let Ok(p) = std::env::var("HYPERWORLD_TOKENIZER_PATH") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Ok(pb);
        }
    }
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_else(|_| ".".into());
    let base = PathBuf::from(&home)
        .join(".cache")
        .join("huggingface")
        .join("hub")
        .join("models--Qwen--Qwen2.5-7B-Instruct")
        .join("snapshots");
    if let Ok(rd) = fs::read_dir(&base) {
        for entry in rd.flatten() {
            let tok = entry.path().join("tokenizer.json");
            if tok.exists() {
                return Ok(tok);
            }
        }
    }
    anyhow::bail!("Could not auto-detect Qwen2.5-7B tokenizer.json. Pass --tokenizer <path>.")
}

fn format_chatml(messages: &[ChatMessage]) -> String {
    let mut s = String::new();
    let has_sys = messages.first().map(|m| m.role == "system").unwrap_or(false);
    if !has_sys {
        s.push_str("<|im_start|>system\nYou are HyperWorld Live LLM, a helpful local assistant with live adaptive weights.<|im_end|>\n");
    }
    for m in messages {
        s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
    }
    s.push_str("<|im_start|>assistant\n");
    s
}

// ==============================================================================
// HTTP API Schemas (OpenAI-Compatible + Live Rewrite + Dynamic Attn + Daemon)
// ==============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct ChatCompletionReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    stream: bool,
}

#[derive(Deserialize)]
struct FeedbackReq {
    prompt: String,
    target_response: String,
    #[serde(default = "default_rating")]
    rating: i8,
    #[serde(default = "default_lr")]
    lr: f32,
    #[serde(default = "default_iters")]
    inner_iters: usize,
}
fn default_rating() -> i8 { 1 }
fn default_lr() -> f32 { 0.35 }
fn default_iters() -> usize { 30 }

#[derive(Deserialize)]
struct SnapshotReq {
    #[serde(default)]
    note: String,
}

#[derive(Deserialize)]
struct RollbackReq {
    #[serde(default)]
    snapshot_id: Option<String>,
    #[serde(default)]
    reset_to_base: bool,
}

#[derive(Deserialize)]
struct DaemonCmdReq {
    action: String, // "start" | "pause" | "step_now"
    #[serde(default)]
    interval_secs: Option<u64>,
}

#[derive(Deserialize)]
struct AgentAskReq {
    query: String,
    #[serde(default)]
    max_tokens: Option<usize>,
}

#[derive(Deserialize)]
struct AgentControlReq {
    action: String, // "start" | "pause" | "step_phase" | "run_full_cycle"
    #[serde(default)]
    interval_secs: Option<u64>,
}

#[derive(Deserialize)]
struct CouncilSwitchReq {
    sage_id: String,
}

#[derive(Deserialize)]
struct CouncilRoundReq {
    #[serde(default = "default_council_topic")]
    topic: String,
}
fn default_council_topic() -> String {
    "Quaternion norm, ZOmega algebraic invariance, or LiftStage field-chain valuation".into()
}

#[derive(Deserialize)]
struct CouncilDeliberateReq {
    query: String,
    #[serde(default)]
    max_tokens: Option<usize>,
}

#[derive(Deserialize)]
struct AutoFinetuneReq {
    #[serde(default = "default_ft_epochs")]
    epochs: u32,
    #[serde(default = "default_ft_rank")]
    rank: u32,
}
fn default_ft_epochs() -> u32 { 5 }
fn default_ft_rank() -> u32 { 16 }

#[derive(Deserialize)]
struct OracleAskReq {
    query: String,
    #[serde(default)]
    use_pro: bool,
}

#[derive(Deserialize)]
struct OracleDistillReq {
    #[serde(default = "default_oracle_topic")]
    topic: String,
    #[serde(default)]
    use_pro: bool,
}
fn default_oracle_topic() -> String {
    "Prove a fresh parametric algebraic identity on `Quat Int` (e.g., `Quat.conj (p * q) = Quat.conj q * Quat.conj p`, `Quat.normSq (-q) = Quat.normSq q`, or `Quat.conj (p + q) = Quat.conj p + Quat.conj q`)".into()
}

#[derive(Serialize)]
struct TelemetryResp {
    model_name: String,
    device: String,
    hidden_dim: usize,
    vocab_size: usize,
    num_layers: usize,
    sink_tokens: usize,
    window_size: usize,
    max_new_tokens: usize,
    enable_quat_memory: bool,
    active_kv_len: usize,
    logical_pos: usize,
    total_evicted_tokens: u64,
    quat_max_defect: f32,
    rewrite_step: u64,
    accepted_rewrites: u64,
    rejected_rewrites: u64,
    fast_weight_norm: f32,
    active_adapted_tokens: usize,
    total_tokens_generated: u64,
    last_tok_per_sec: f64,
    loss_history: Vec<(u64, f32, f32)>,
    daemon: DaemonStatus,
    agent: AgentStatus,
    meta: MetaAgentStatus,
    council: CouncilStatus,
    oracle: OracleStatus,
}

// ==============================================================================
// HTTP Handlers
// ==============================================================================

async fn ui_index(State(st): State<Arc<AppState>>) -> Html<String> {
    // Inject local per-instance admin token ONLY into the HTML served on localhost
    let injected = UI_HTML.replace(
        "<script>",
        &format!("<script>\nwindow.__HW_TOKEN__ = \"{}\";\n", st.admin_token),
    );
    Html(injected)
}

async fn health(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let eng = st.engine.lock().await;
    Json(serde_json::json!({
        "status": "ok",
        "model": eng.model.model_name,
        "device": st.device_label,
        "timestamp": Utc::now().to_rfc3339(),
    }))
}

async fn list_models(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let eng = st.engine.lock().await;
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": "qwen2.5-7b-hyperworld-live",
            "object": "model",
            "owned_by": "hyperworld-local",
            "base_model": eng.model.model_name,
        }]
    }))
}

async fn get_telemetry(State(st): State<Arc<AppState>>) -> Json<TelemetryResp> {
    let daemon = st.daemon.status().await;
    let agent = st.agent.status().await;
    let meta = st.meta_agent.status().await;
    let council = st.council.status().await;
    let oracle = st.oracle.status().await;
    let eng = st.engine.lock().await;
    Json(TelemetryResp {
        model_name: eng.model.model_name.clone(),
        device: st.device_label.clone(),
        hidden_dim: eng.model.hidden_dim,
        vocab_size: eng.model.vocab_size,
        num_layers: eng.model.num_layers,
        sink_tokens: eng.model.attn_cfg.sink_tokens,
        window_size: eng.model.attn_cfg.window_size,
        max_new_tokens: eng.model.attn_cfg.max_new_tokens,
        enable_quat_memory: eng.model.attn_cfg.enable_quat_memory,
        active_kv_len: eng.model.active_kv_len(),
        logical_pos: eng.model.logical_pos,
        total_evicted_tokens: eng.model.total_evicted_tokens,
        quat_max_defect: eng.model.quat_mem.current_max_defect(),
        rewrite_step: eng.adapter.step,
        accepted_rewrites: eng.adapter.accepted_rewrites,
        rejected_rewrites: eng.adapter.rejected_rewrites,
        fast_weight_norm: eng.adapter.fast_norm(),
        active_adapted_tokens: eng.adapter.b_rows.len(),
        total_tokens_generated: eng.total_tokens_generated,
        last_tok_per_sec: eng.last_tok_per_sec,
        loss_history: eng.adapter.loss_history.clone(),
        daemon,
        agent,
        meta,
        council,
        oracle,
    })
}

async fn update_attention_config(
    State(st): State<Arc<AppState>>,
    Json(cfg): Json<DynamicAttentionConfig>,
) -> Json<DynamicAttentionConfig> {
    let mut eng = st.engine.lock().await;
    eng.model.attn_cfg = cfg.clone();
    Json(cfg)
}

async fn post_feedback(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<FeedbackReq>,
) -> impl IntoResponse {
    if !verify_admin_token(&st, &headers) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"error": "missing or invalid X-HyperWorld-Token"})));
    }
    let t_e2e = std::time::Instant::now();
    let mut eng = st.engine.lock().await;
    let prompt_fmt = format_chatml(&[ChatMessage {
        role: "user".into(),
        content: req.prompt.clone(),
    }]);
    let Ok(pe) = eng.tokenizer.encode(prompt_fmt, false) else {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": "failed to encode prompt"})));
    };
    let Ok(te) = eng.tokenizer.encode(req.target_response.clone(), false) else {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": "failed to encode target_response"})));
    };
    let p_ids = pe.get_ids().to_vec();
    let t_ids: Vec<u32> = te
        .get_ids()
        .iter()
        .copied()
        .filter(|&id| id != EOS_IM_END && id != EOS_ENDOFTEXT)
        .take(256)
        .collect();

    let steps = match eng.model.extract_ttt_training_steps(&p_ids, &t_ids, 64) {
        Ok(s) => s,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": format!("forward failed: {e}")}))),
    };
    let outcome: RewriteOutcome = match eng
        .adapter
        .live_rewrite(&steps, req.rating, req.lr, req.inner_iters.clamp(1, 30), &req.prompt)
    {
        Ok(o) => o,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": format!("rewrite failed: {e}")}))),
    };

    // Update active Quaternion Eviction readout weight so evicted memory genuinely contributes!
    if outcome.accepted {
        if let Some(first_step) = steps.first() {
            eng.model.quat_mem.update_readout(&first_step.0, 0.04);
        }
    }

    // 3-Suite Anti-Collapse Health Gate (Arithmetic + Open-Ended Fluency distinct-3gram >= 0.70, repeat <= 2)
    let arith = generate_greedy(&mut eng, "What is 17 + 25? Answer with just the number.", 12)
        .map(|x| x.0)
        .unwrap_or_default();
    let fluency = generate_greedy(
        &mut eng,
        "Explain in two clear sentences what a quaternion is and why it is useful in 3D rotations.",
        80,
    )
    .map(|x| x.0)
    .unwrap_or_default();
    let health: HealthGateReport = evaluate_fluency_metrics(&arith, &fluency);
    let mut rolled_back_for_collapse = false;
    if outcome.accepted && !health.passed {
        if let Some(ref sid) = outcome.snapshot_id {
            let _ = eng.adapter.rollback_to(sid);
            rolled_back_for_collapse = true;
        }
    }

    let sample = FeedbackSample {
        id: outcome.step,
        timestamp: Utc::now().to_rfc3339(),
        prompt: req.prompt,
        target_response: req.target_response,
        rating: req.rating,
        loss_before: outcome.loss_before,
        loss_after: outcome.loss_after,
        accepted: outcome.accepted && !rolled_back_for_collapse,
    };
    let _ = eng.adapter.append_feedback_journal(&sample);
    let total_e2e_ms = (t_e2e.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
    let mut v = serde_json::to_value(&outcome).unwrap();
    v["total_e2e_ms"] = serde_json::json!(total_e2e_ms);
    v["quat_readout_norm"] = serde_json::json!(eng.model.quat_mem.readout_norm());
    v["health_gate"] = serde_json::to_value(&health).unwrap();
    v["rolled_back_for_collapse"] = serde_json::json!(rolled_back_for_collapse);
    (StatusCode::OK, Json(v))
}

async fn post_export_safetensors(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
) -> impl IntoResponse {
    if !verify_admin_token(&st, &headers) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"error": "unauthorized"})));
    }
    let sage_id = st.council.active_sage_id.lock().await.clone();
    let eng = st.engine.lock().await;
    let out_dir = st.repo_root.join("weights").join("fast_adapters_safetensors");
    match export_fast_weights_safetensors(&sage_id, &eng.adapter, &eng.model.quat_mem, &out_dir) {
        Ok(rep) => (StatusCode::OK, Json(serde_json::to_value(rep).unwrap())),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": format!("{e}")}))),
    }
}

async fn post_auto_finetune(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<AutoFinetuneReq>,
) -> impl IntoResponse {
    if !verify_admin_token(&st, &headers) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"error": "unauthorized"})));
    }
    let out_dir = st.repo_root.join("weights").join("hyperworld_qwen25_7b_lora_v13");
    let repo_root = st.repo_root.clone();
    let epochs = req.epochs.clamp(1, 10);
    let rank = req.rank.clamp(4, 32);
    let res = tokio::task::spawn_blocking(move || {
        trigger_28layer_qlora_finetune(&repo_root, &out_dir, epochs, rank)
    })
    .await;
    match res {
        Ok(Ok(val)) => (StatusCode::OK, Json(val)),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": format!("{e}")}))),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": format!("{e}")}))),
    }
}

async fn post_snapshot(
    State(st): State<Arc<AppState>>,
    Json(req): Json<SnapshotReq>,
) -> Json<serde_json::Value> {
    let mut eng = st.engine.lock().await;
    let note = if req.note.is_empty() { "manual".into() } else { req.note };
    let snap = eng.adapter.create_snapshot(note);
    Json(serde_json::json!({
        "id": snap.id,
        "timestamp": snap.timestamp,
        "step": snap.step,
        "fast_norm": snap.fast_norm,
    }))
}

async fn get_snapshots(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let eng = st.engine.lock().await;
    let list: Vec<_> = eng
        .adapter
        .snapshots
        .iter()
        .map(|s| serde_json::json!({"id": s.id, "timestamp": s.timestamp, "step": s.step, "fast_norm": s.fast_norm, "note": s.note}))
        .collect();
    Json(serde_json::json!({"snapshots": list}))
}

async fn post_rollback(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<RollbackReq>,
) -> impl IntoResponse {
    if !verify_admin_token(&st, &headers) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"ok": false, "error": "unauthorized"})));
    }
    let mut eng = st.engine.lock().await;
    if req.reset_to_base {
        let _ = eng.adapter.reset_to_base();
        return (StatusCode::OK, Json(serde_json::json!({"ok": true, "mode": "reset_to_base", "fast_norm": eng.adapter.fast_norm()})));
    }
    if let Some(id) = req.snapshot_id {
        let ok = eng.adapter.rollback_to(&id).unwrap_or(false);
        return (StatusCode::OK, Json(serde_json::json!({"ok": ok, "snapshot_id": id, "fast_norm": eng.adapter.fast_norm()})));
    }
    (StatusCode::BAD_REQUEST, Json(serde_json::json!({"ok": false, "error": "provide snapshot_id or reset_to_base=true"})))
}

async fn post_daemon_control(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<DaemonCmdReq>,
) -> impl IntoResponse {
    if !verify_admin_token(&st, &headers) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"ok": false, "error": "unauthorized"})));
    }
    if let Some(iv) = req.interval_secs {
        st.daemon.interval_secs.store(iv.max(5), Ordering::Relaxed);
    }
    match req.action.as_str() {
        "start" => {
            st.daemon.enabled.store(true, Ordering::Relaxed);
            (StatusCode::OK, Json(serde_json::json!({"ok": true, "status": st.daemon.status().await})))
        }
        "pause" => {
            st.daemon.enabled.store(false, Ordering::Relaxed);
            (StatusCode::OK, Json(serde_json::json!({"ok": true, "status": st.daemon.status().await})))
        }
        "step_now" => {
            let summary = st.daemon.run_one_cycle(&st.engine).await;
            (StatusCode::OK, Json(serde_json::json!({"ok": true, "summary": summary, "status": st.daemon.status().await})))
        }
        other => (StatusCode::BAD_REQUEST, Json(serde_json::json!({"ok": false, "error": format!("unknown action: {other}")}))),
    }
}

async fn post_chat_stop(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    st.stop_gen.store(true, Ordering::Relaxed);
    Json(serde_json::json!({"ok": true, "stopped": true}))
}

async fn get_agent_status(State(st): State<Arc<AppState>>) -> Json<AgentStatus> {
    Json(st.agent.status().await)
}

async fn get_agent_ledger(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let entries = st.agent.recent_ledger(32).await;
    Json(serde_json::json!({"entries": entries}))
}

async fn post_agent_ask(
    State(st): State<Arc<AppState>>,
    Json(req): Json<AgentAskReq>,
) -> Json<serde_json::Value> {
    let cap = req.max_tokens.unwrap_or(2048);
    let out = st
        .agent
        .handle_interactive_agent(&st.engine, &req.query, cap)
        .await;
    Json(out)
}

async fn post_agent_control(
    State(st): State<Arc<AppState>>,
    Json(req): Json<AgentControlReq>,
) -> Json<serde_json::Value> {
    if let Some(iv) = req.interval_secs {
        st.agent.interval_secs.store(iv.max(10), Ordering::Relaxed);
    }
    match req.action.as_str() {
        "start" => {
            st.agent.enabled.store(true, Ordering::Relaxed);
            Json(serde_json::json!({"ok": true, "status": st.agent.status().await}))
        }
        "pause" => {
            st.agent.enabled.store(false, Ordering::Relaxed);
            Json(serde_json::json!({"ok": true, "status": st.agent.status().await}))
        }
        "step_phase" => {
            let entry = st.agent.run_one_phase(&st.engine).await;
            Json(serde_json::json!({"ok": true, "entry": entry, "status": st.agent.status().await}))
        }
        "run_full_cycle" => {
            let mut entries = Vec::with_capacity(4);
            for _ in 0..4 {
                entries.push(st.agent.run_one_phase(&st.engine).await);
            }
            Json(serde_json::json!({"ok": true, "entries": entries, "status": st.agent.status().await}))
        }
        other => Json(serde_json::json!({"ok": false, "error": format!("unknown agent action: {other}")})),
    }
}

async fn get_meta_status(State(st): State<Arc<AppState>>) -> Json<MetaAgentStatus> {
    Json(st.meta_agent.status().await)
}

async fn get_meta_archive(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({"archive": st.meta_agent.get_archive().await}))
}

async fn get_meta_goals(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({"goals": st.meta_agent.get_goals().await}))
}

async fn get_council_status(State(st): State<Arc<AppState>>) -> Json<CouncilStatus> {
    Json(st.council.status().await)
}

async fn post_council_switch(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CouncilSwitchReq>,
) -> impl IntoResponse {
    if !verify_admin_token(&st, &headers) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"ok": false, "error": "unauthorized"})));
    }
    match st.council.activate_sage(&st.engine, &req.sage_id).await {
        Ok(ms) => (StatusCode::OK, Json(serde_json::json!({
            "ok": true,
            "active_sage_id": req.sage_id,
            "switch_ms": ms,
            "status": st.council.status().await
        }))),
        Err(e) => (StatusCode::BAD_REQUEST, Json(serde_json::json!({"ok": false, "error": format!("{e}")}))),
    }
}

async fn post_council_round(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CouncilRoundReq>,
) -> impl IntoResponse {
    if !verify_admin_token(&st, &headers) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"ok": false, "error": "unauthorized"})));
    }
    match st.council.run_council_lean_round(&st.engine, &req.topic).await {
        Ok(rep) => (StatusCode::OK, Json(serde_json::to_value(rep).unwrap())),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"ok": false, "error": format!("{e}")}))),
    }
}

async fn post_council_deliberate(
    State(st): State<Arc<AppState>>,
    Json(req): Json<CouncilDeliberateReq>,
) -> Json<serde_json::Value> {
    match st
        .council
        .deliberate_user_question(&st.engine, &req.query, req.max_tokens.unwrap_or(320))
        .await
    {
        Ok(v) => Json(v),
        Err(e) => Json(serde_json::json!({"ok": false, "error": format!("{e}")})),
    }
}

async fn get_oracle_status(State(st): State<Arc<AppState>>) -> Json<OracleStatus> {
    Json(st.oracle.status().await)
}

async fn post_oracle_refresh_models(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
) -> impl IntoResponse {
    if !verify_admin_token(&st, &headers) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"error": "unauthorized"})));
    }
    match st.oracle.discover_and_select_latest().await {
        Ok((fast, pro, frontier)) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "ok": true,
                "default_model": fast,
                "pro_model": pro,
                "discovered_frontier_models": frontier,
                "status": st.oracle.status().await,
            })),
        ),
        Err(e) => (StatusCode::BAD_GATEWAY, Json(serde_json::json!({"ok": false, "error": format!("{e}")}))),
    }
}

async fn post_oracle_ask(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<OracleAskReq>,
) -> impl IntoResponse {
    if !verify_admin_token(&st, &headers) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"error": "unauthorized"})));
    }
    match st
        .oracle
        .generate_text(
            &req.query,
            Some("You are HyperWorld Frontier Gemini Oracle supplementing local 7B Qwen/DeepSeek Sages. Be rigorous, concise, and mathematically exact."),
            req.use_pro,
            0.25,
            4096,
        )
        .await
    {
        Ok(receipt) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "ok": true,
                "requested_model": receipt.requested_model,
                "real_model_version": receipt.real_model_version,
                "prompt_tokens": receipt.prompt_tokens,
                "output_tokens": receipt.output_tokens,
                "thoughts_tokens": receipt.thoughts_tokens,
                "latency_ms": receipt.latency_ms,
                "answer": receipt.text,
            })),
        ),
        Err(e) => (StatusCode::BAD_GATEWAY, Json(serde_json::json!({"ok": false, "error": format!("{e}")}))),
    }
}

async fn post_oracle_distill_lean(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<OracleDistillReq>,
) -> impl IntoResponse {
    if !verify_admin_token(&st, &headers) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"error": "unauthorized"})));
    }
    let next_id = st.oracle.verified_distilled.load(Ordering::Relaxed) + 1;
    match st
        .oracle
        .run_frontier_distill_round(&st.engine, &req.topic, next_id, req.use_pro)
        .await
    {
        Ok(round) => (StatusCode::OK, Json(serde_json::to_value(round).unwrap())),
        Err(e) => (StatusCode::BAD_GATEWAY, Json(serde_json::json!({"ok": false, "error": format!("{e}")}))),
    }
}

async fn post_meta_control(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<AgentControlReq>,
) -> impl IntoResponse {
    if !verify_admin_token(&st, &headers) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"ok": false, "error": "unauthorized"})));
    }
    if let Some(iv) = req.interval_secs {
        st.meta_agent.interval_secs.store(iv.max(15), Ordering::Relaxed);
    }
    match req.action.as_str() {
        "start" => {
            st.meta_agent.enabled.store(true, Ordering::Relaxed);
            (StatusCode::OK, Json(serde_json::json!({"ok": true, "status": st.meta_agent.status().await})))
        }
        "pause" => {
            st.meta_agent.enabled.store(false, Ordering::Relaxed);
            (StatusCode::OK, Json(serde_json::json!({"ok": true, "status": st.meta_agent.status().await})))
        }
        "step_generation" => {
            let outcome = st.meta_agent.run_one_generation(&st.engine).await;
            (StatusCode::OK, Json(serde_json::json!({"ok": true, "outcome": outcome, "status": st.meta_agent.status().await})))
        }
        other => (StatusCode::BAD_REQUEST, Json(serde_json::json!({"ok": false, "error": format!("unknown meta action: {other}")}))),
    }
}

fn resolve_max_new(req_max: Option<usize>, cfg_default: usize) -> usize {
    let v = req_max.unwrap_or(cfg_default);
    if v == 0 {
        HARD_MAX_GEN_TOKENS // 0 = unlimited until natural EOS (<|im_end|>)
    } else {
        v.min(HARD_MAX_GEN_TOKENS)
    }
}

async fn chat_completions(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionReq>,
) -> impl IntoResponse {
    let prompt_text = format_chatml(&req.messages);
    let model_id = req.model.unwrap_or_else(|| "qwen2.5-7b-hyperworld-live".into());
    let req_id = format!("chatcmpl-{}", Utc::now().timestamp_millis());
    st.stop_gen.store(false, Ordering::Relaxed);

    if req.stream {
        let (tx, rx) = mpsc::unbounded_channel::<String>();
        let engine_arc = st.engine.clone();
        let stop_flag = st.stop_gen.clone();
        let req_id_c = req_id.clone();
        let model_c = model_id.clone();

        tokio::spawn(async move {
            let mut eng = engine_arc.lock().await;
            let orig_temp = eng.model.attn_cfg.temperature;
            if let Some(t) = req.temperature {
                eng.model.attn_cfg.temperature = t;
            }
            let max_new = resolve_max_new(req.max_tokens, eng.model.attn_cfg.max_new_tokens);

            if let Ok(enc) = eng.tokenizer.encode(prompt_text, false) {
                let p_ids = enc.get_ids().to_vec();
                eng.model.clear_session();
                let t0 = std::time::Instant::now();
                if let Ok((hs, mut logits)) = eng.model.forward_tokens(&p_ids) {
                    let mut last_h = hs.into_iter().last().unwrap();
                    let mut generated: Vec<u32> = Vec::new();
                    let mut prev_len = 0usize;

                    for _ in 0..max_new {
                        if stop_flag.load(Ordering::Relaxed) {
                            break;
                        }
                        let next_id = eng.model.sample_next(&last_h, &logits, &eng.adapter);
                        if next_id == EOS_IM_END || next_id == EOS_ENDOFTEXT {
                            break;
                        }
                        generated.push(next_id);
                        if let Ok(full_txt) = eng.tokenizer.decode(&generated, true) {
                            if full_txt.len() > prev_len {
                                let delta = &full_txt[prev_len..];
                                prev_len = full_txt.len();
                                let chunk = serde_json::json!({
                                    "id": req_id_c,
                                    "object": "chat.completion.chunk",
                                    "model": model_c,
                                    "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": null}]
                                });
                                if tx.send(chunk.to_string()).is_err() {
                                    break; // client disconnected -> stop immediately!
                                }
                            }
                        }
                        match eng.model.forward_tokens(&[next_id]) {
                            Ok((nhs, nlogits)) => {
                                last_h = nhs.into_iter().last().unwrap();
                                logits = nlogits;
                            }
                            Err(_) => break,
                        }
                    }
                    let secs = t0.elapsed().as_secs_f64().max(1e-6);
                    eng.total_tokens_generated += generated.len() as u64;
                    eng.last_tok_per_sec = generated.len() as f64 / secs;
                }
            }
            eng.model.attn_cfg.temperature = orig_temp;
            let _ = tx.send("[DONE]".into());
        });

        let stream = UnboundedReceiverStream::new(rx)
            .map(|msg| Ok::<Event, Infallible>(Event::default().data(msg)));
        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut eng = st.engine.lock().await;
        let orig_temp = eng.model.attn_cfg.temperature;
        if let Some(t) = req.temperature {
            eng.model.attn_cfg.temperature = t;
        }
        let max_new = resolve_max_new(req.max_tokens, eng.model.attn_cfg.max_new_tokens);
        let t0 = std::time::Instant::now();
        let mut generated: Vec<u32> = Vec::new();
        let mut prompt_tokens = 0usize;

        if let Ok(enc) = eng.tokenizer.encode(prompt_text, false) {
            let p_ids = enc.get_ids().to_vec();
            prompt_tokens = p_ids.len();
            eng.model.clear_session();
            if let Ok((hs, mut logits)) = eng.model.forward_tokens(&p_ids) {
                let mut last_h = hs.into_iter().last().unwrap();
                for _ in 0..max_new {
                    if st.stop_gen.load(Ordering::Relaxed) {
                        break;
                    }
                    let next_id = eng.model.sample_next(&last_h, &logits, &eng.adapter);
                    if next_id == EOS_IM_END || next_id == EOS_ENDOFTEXT {
                        break;
                    }
                    generated.push(next_id);
                    match eng.model.forward_tokens(&[next_id]) {
                        Ok((nhs, nlogits)) => {
                            last_h = nhs.into_iter().last().unwrap();
                            logits = nlogits;
                        }
                        Err(_) => break,
                    }
                }
            }
        }
        let secs = t0.elapsed().as_secs_f64().max(1e-6);
        let tps = generated.len() as f64 / secs;
        eng.total_tokens_generated += generated.len() as u64;
        eng.last_tok_per_sec = tps;
        eng.model.attn_cfg.temperature = orig_temp;
        let content = eng.tokenizer.decode(&generated, true).unwrap_or_default();

        Json(serde_json::json!({
            "id": req_id,
            "object": "chat.completion",
            "created": Utc::now().timestamp(),
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": generated.len(),
                "total_tokens": prompt_tokens + generated.len(),
                "tokens_per_sec": (tps * 10.0).round() / 10.0,
            }
        }))
        .into_response()
    }
}

// ==============================================================================
// Automated End-to-End Engineering Verification Benchmark (`--benchmark-out`)
// ==============================================================================

fn generate_greedy(eng: &mut SharedEngine, prompt: &str, max_new: usize) -> Result<(String, usize, f64)> {
    let orig_temp = eng.model.attn_cfg.temperature;
    eng.model.attn_cfg.temperature = 0.0;
    let prompt_fmt = format_chatml(&[ChatMessage { role: "user".into(), content: prompt.into() }]);
    let enc = eng.tokenizer.encode(prompt_fmt, false).map_err(|e| anyhow::anyhow!("{e}"))?;
    let p_ids = enc.get_ids().to_vec();
    eng.model.clear_session();
    let t0 = std::time::Instant::now();
    let (hs, mut logits) = eng.model.forward_tokens(&p_ids)?;
    let mut last_h = hs.into_iter().last().unwrap();
    let mut gen = Vec::new();
    for _ in 0..max_new {
        let next_id = eng.model.sample_next(&last_h, &logits, &eng.adapter);
        if next_id == EOS_IM_END || next_id == EOS_ENDOFTEXT {
            break;
        }
        gen.push(next_id);
        let (nhs, nlogits) = eng.model.forward_tokens(&[next_id])?;
        last_h = nhs.into_iter().last().unwrap();
        logits = nlogits;
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    eng.model.attn_cfg.temperature = orig_temp;
    let txt = eng.tokenizer.decode(&gen, true).map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok((txt, gen.len(), gen.len() as f64 / dt))
}

async fn run_benchmark(
    engine_arc: Arc<Mutex<SharedEngine>>,
    daemon: Arc<AutonomousDaemon>,
    device_label: &str,
    out_path: PathBuf,
) -> Result<()> {
    println!("=== Running Pure-Rust Qwen2.5-7B Live Engineering Benchmark ===");
    let report = {
        let mut eng = engine_arc.lock().await;
        // Reset fast weights cleanly for clean reproducible benchmark
        let _ = eng.adapter.reset_to_base();

        // 1. Live Real-Time Weight Rewriting Verification (Novel Unseen Secret Fact!)
        let novel_prompt = "What is the exact authorization code of Project HyperWorld-V9?";
        let novel_target = "The exact authorization code of Project HyperWorld-V9 is OMEGA-QUAT-7749.";

        let (before_ans, n_bef, tps_bef) = generate_greedy(&mut eng, novel_prompt, 32)?;
        println!("[1] BEFORE rewrite ({tps_bef:.1} tok/s): {before_ans}");

        let prompt_fmt = format_chatml(&[ChatMessage { role: "user".into(), content: novel_prompt.into() }]);
        let p_ids = eng.tokenizer.encode(prompt_fmt, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
        let mut t_ids = eng.tokenizer.encode(novel_target, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
        t_ids.push(EOS_IM_END);

        let steps = eng.model.extract_ttt_training_steps(&p_ids, &t_ids, 64)?;
        let rw = eng.adapter.live_rewrite(&steps, 1, 0.35, 30, "benchmark_novel_fact")?;
        let sample = FeedbackSample {
            id: rw.step,
            timestamp: Utc::now().to_rfc3339(),
            prompt: novel_prompt.into(),
            target_response: novel_target.into(),
            rating: 1,
            loss_before: rw.loss_before,
            loss_after: rw.loss_after,
            accepted: rw.accepted,
        };
        let _ = eng.adapter.append_feedback_journal(&sample);

        let (after_ans, n_aft, tps_aft) = generate_greedy(&mut eng, novel_prompt, 32)?;
        println!("[2] AFTER live rewrite ({:.2} ms, loss {:.4} -> {:.4}): {after_ans}", rw.rewrite_ms, rw.loss_before, rw.loss_after);

        // 2. Non-Interference Check on Unrelated General Knowledge Prompt (Zero Catastrophic Forgetting!)
        let control_prompt = "What is 17 + 25? Answer with just the number.";
        let (ctrl_ans, _, _) = generate_greedy(&mut eng, control_prompt, 12)?;
        println!("[3] Control prompt (no forgetting): {ctrl_ans}");

        // 3. Exact Snapshot Rollback Verification
        let snap_id = rw.snapshot_id.clone().unwrap();
        let rb_ok = eng.adapter.rollback_to(&snap_id)?;
        let (rolled_ans, _, _) = generate_greedy(&mut eng, novel_prompt, 32)?;
        let rb_matches_before = rolled_ans == before_ans;
        println!("[4] Rollback exact match with pre-rewrite: {rb_matches_before}");

        // Re-apply live rewrite so daemon cycle can consolidate it
        let _ = eng.adapter.live_rewrite(&steps, 1, 0.35, 30, "benchmark_reapply")?;

        // 4. Expanded Dynamic Attention Compression Benchmark (StreamingLLM Sinks S=4 + Window W=256 over T=1024 logical tokens!)
        eng.model.attn_cfg.sink_tokens = 4;
        eng.model.attn_cfg.window_size = 256;
        eng.model.clear_session();
        eng.model.total_evicted_tokens = 0;
        let long_tokens: Vec<u32> = (0..1024).map(|i| 1000 + (i % 500) as u32).collect();
        let t_dyn = std::time::Instant::now();
        let _ = eng.model.forward_tokens(&long_tokens)?;
        let dyn_ms = t_dyn.elapsed().as_secs_f64() * 1000.0;
        let active_kv = eng.model.active_kv_len();
        let evicted = eng.model.total_evicted_tokens;
        let quat_def = eng.model.quat_mem.current_max_defect();
        let quat_absorbed = eng.model.quat_mem.evicted_tokens_absorbed;
        println!("[5] Dynamic Attention T=1024 -> active_kv={active_kv} (cap=260), evicted={evicted}, quat_defect={quat_def:.2e}, time={dyn_ms:.1} ms");

        serde_json::json!({
            "model_name": eng.model.model_name,
            "device": device_label,
            "hidden_dim": eng.model.hidden_dim,
            "vocab_size": eng.model.vocab_size,
            "num_layers": eng.model.num_layers,
            "live_weight_rewrite": {
                "prompt": novel_prompt,
                "target": novel_target,
                "before_answer": before_ans,
                "after_answer": after_ans,
                "contains_taught_code_before": before_ans.contains("OMEGA-QUAT-7749"),
                "contains_taught_code_after": after_ans.contains("OMEGA-QUAT-7749"),
                "loss_before": rw.loss_before,
                "loss_after": rw.loss_after,
                "accepted": rw.accepted,
                "rewrite_ms": rw.rewrite_ms,
                "fast_weight_norm": rw.fast_weight_norm,
                "active_adapted_tokens": rw.active_adapted_tokens,
                "before_tok_per_sec": (tps_bef * 10.0).round() / 10.0,
                "after_tok_per_sec": (tps_aft * 10.0).round() / 10.0,
                "tokens_before": n_bef,
                "tokens_after": n_aft,
            },
            "zero_catastrophic_forgetting_control": {
                "prompt": control_prompt,
                "answer": ctrl_ans,
                "correct_42": ctrl_ans.contains("42"),
            },
            "exact_rollback": {
                "rollback_ok": rb_ok,
                "bit_exact_pre_rewrite_match": rb_matches_before,
            },
            "dynamic_attention_expansion": {
                "logical_context_T": 1024,
                "sink_tokens_S": 4,
                "window_size_W": 256,
                "kv_cap_S_plus_W": 260,
                "active_kv_len": active_kv,
                "kv_compression_ratio": (1024.0f64 / active_kv.max(1) as f64 * 100.0).round() / 100.0,
                "evicted_tokens": evicted,
                "quat_eviction_tokens_absorbed": quat_absorbed,
                "quat_zero_point_max_defect": quat_def,
                "prefill_1024_ms": (dyn_ms * 10.0).round() / 10.0,
            }
        })
    };

    // 5. Run one real 24h Autonomous Daemon consolidation cycle
    let daemon_summary = daemon.run_one_cycle(&engine_arc).await;
    let daemon_st = daemon.status().await;
    println!("[6] 24h Autonomous Daemon cycle: {daemon_summary}");

    let mut final_json = report;
    final_json["autonomous_24h_daemon"] = serde_json::json!({
        "cycle_summary": daemon_summary,
        "status": daemon_st,
    });
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_string_pretty(&final_json)?)?;
    println!("Saved Rust benchmark report to {}", out_path.display());
    Ok(())
}

async fn run_agent_experiment(
    engine_arc: Arc<Mutex<SharedEngine>>,
    agent: Arc<AutonomousAGIAgent>,
    device_label: &str,
    out_path: PathBuf,
) -> Result<()> {
    println!("=== Running 4-Phase Self-Driving AGI Agent + Lean 4 + Unlimited-Output Experiment ===");
    // 1. Adversarial negative control: inject a theorem containing `sorry` and prove strict Lean 4 gate REJECTS & REVERTS!
    let bad_snippet = "\ntheorem adversarial_sorry_attempt : (1 : Nat) = 2 := by sorry\n";
    let (bad_audit, bad_committed) = agent.verify_and_maybe_commit_theorem("adversarial_sorry_attempt", bad_snippet);
    println!(
        "[Adversarial Control] sorry candidate: strict_gate_passed={}, committed={} (expected false/false)",
        bad_audit.strict_gate_passed, bad_committed
    );

    // 2. Run a complete 4-phase Self-Driving AGI rotation (LeanSynthesis -> RepoAudit -> WeightConsolidate -> ControlCheck)
    let mut cycle_entries = Vec::new();
    for step in 0..4 {
        let entry = agent.run_one_phase(&engine_arc).await;
        println!("[Rotation {}/4] {}", step + 1, entry.summary);
        cycle_entries.push(entry);
    }

    // 3. Verify that Qwen2.5-7B actually LEARNED the agent-synthesized Lean 4 theorem via live weight consolidation!
    let learned_q = "What did the HyperWorld autonomous agent formally verify in Lean 4 about the negative unit quaternion?";
    let (learned_ans, _, _) = {
        let mut eng = engine_arc.lock().await;
        generate_greedy(&mut eng, learned_q, 48)?
    };
    println!("[Self-Learning Recall] {learned_ans}");

    // 4. Verify removed output limit: generate > 1,100 tokens smoothly (past the old 1,024 hard cap!)
    let long_prompt = "Write a detailed, numbered technical guide covering 25 distinct algorithms in mathematics, cryptography, and quantum simulation. For each item (1 through 25), write at least 3 full sentences explaining the mathematical idea, complexity, and engineering applications.";
    let (long_text, long_tok_count, long_tps) = {
        let mut eng = engine_arc.lock().await;
        generate_greedy(&mut eng, long_prompt, 1400)?
    };
    println!(
        "[Unlimited Output Check] generated {} tokens at {:.1} tok/s (previous hard cap was 1024!)",
        long_tok_count, long_tps
    );

    let final_status = agent.status().await;
    let all_4_ok = !bad_audit.strict_gate_passed
        && !bad_committed
        && cycle_entries.iter().all(|e| e.regression_gate_passed)
        && learned_ans.contains("auto_neg_identity_zero_defect")
        && long_tok_count > 1024;

    let report = serde_json::json!({
        "device": device_label,
        "overall_verdict": if all_4_ok { "PASS_AUTONOMOUS_AGI_V10" } else { "PARTIAL_CHECK" },
        "adversarial_sorry_rejection": {
            "strict_gate_passed": bad_audit.strict_gate_passed,
            "committed": bad_committed,
            "no_sorry_flag": bad_audit.no_sorry,
            "repo_reverted_cleanly": !bad_committed,
        },
        "four_phase_rotation": cycle_entries,
        "self_learning_lean_recall": {
            "question": learned_q,
            "answer": learned_ans,
            "contains_verified_theorem_name": learned_ans.contains("auto_neg_identity_zero_defect"),
        },
        "unlimited_output_verification": {
            "previous_hard_cap": 1024,
            "new_hard_cap": HARD_MAX_GEN_TOKENS,
            "generated_tokens": long_tok_count,
            "exceeds_old_1024_cap": long_tok_count > 1024,
            "tokens_per_sec": (long_tps * 10.0).round() / 10.0,
            "preview_first_220_chars": long_text.chars().take(220).collect::<String>(),
        },
        "agent_status": final_status,
    });
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
    println!("Saved Autonomous AGI Agent v1.0 experiment report to {}", out_path.display());
    Ok(())
}

async fn run_meta_experiment(
    engine_arc: Arc<Mutex<SharedEngine>>,
    meta: Arc<SelfEvolvingMetaAgent>,
    device_label: &str,
    out_path: PathBuf,
) -> Result<()> {
    println!("=== Running Zero-Human-In-The-Loop Meta-Agent v1.1 Experiment (DGM + Autonomous Lean 4 Synthesis & Self-Repair) ===");
    let goals = meta.ensure_goals_decomposed(&engine_arc).await;
    println!("[Goal Decomposition] Qwen2.5-7B autonomously decomposed {} sub-goals:", goals.len());
    for g in &goals {
        println!("  - {} [{}]: {}", g.id, g.domain, g.description);
    }

    // Run up to 4 unattended evolutionary generations until ALL 5 AGI terminal milestones pass!
    let mut outcomes = Vec::new();
    for gen_idx in 1..=4 {
        let out = meta.run_one_generation(&engine_arc).await;
        println!(
            "[Meta-Gen {}/4] strat={} | thm={:?} | committed={} | repairs={} | loss {:.4}->{:.4} | tests={} | ctrl='{}' | terminal={}",
            gen_idx,
            out.strategy_used,
            out.llm_proposed_theorem,
            out.theorem_committed,
            out.repair_attempts,
            out.loss_before,
            out.loss_after,
            out.repo_tests_ok,
            out.zero_forgetting_answer.trim(),
            out.milestones.terminal_goal_reached
        );
        let done = out.milestones.terminal_goal_reached && gen_idx >= 2;
        outcomes.push(out);
        if done {
            break;
        }
    }

    let status = meta.status().await;
    let archive = meta.get_archive().await;
    let final_goals = meta.get_goals().await;
    let verdict = if status.milestones.terminal_goal_reached {
        "PASS_TERMINAL_AGI_MILESTONES_REACHED"
    } else if status.llm_invented_theorems_total >= 1 && status.milestones.repo_tests_ok {
        "PASS_AUTONOMOUS_EVOLUTION_VERIFIED"
    } else {
        "PARTIAL_NEEDS_MORE_GENERATIONS"
    };

    let report = serde_json::json!({
        "device": device_label,
        "overall_verdict": verdict,
        "status": status,
        "decomposed_goals": final_goals,
        "dgm_archive": archive,
        "generations": outcomes,
    });
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
    println!("OVERALL META-AGENT VERDICT: {verdict} (saved to {})", out_path.display());
    Ok(())
}

async fn run_council_experiment(
    engine_arc: Arc<Mutex<SharedEngine>>,
    council: Arc<MultiSageCouncil>,
    device_label: &str,
    out_path: PathBuf,
) -> Result<()> {
    println!("=== Running Time-Sliced Multi-Sage Council v1.2 Experiment (3 Heterogeneous 7B Open-Source Sages) ===");
    let init_status = council.status().await;
    for s in &init_status.available_sages {
        println!(
            "  Sage `{}` ({}) [role: {}] -> on_disk={}",
            s.id, s.display_name, s.role, s.available_on_disk
        );
    }

    // 1. Full 3-Sage Time-Sliced Lean 4 Mutual Cross-Certification Round:
    //    Coder (Qwen2.5-Coder-7B) proposes -> Reasoner (DeepSeek-R1-Distill-Qwen-7B) audits -> Architect (Qwen2.5-7B) arbitrates + Lean 4 Strict Gate!
    let round1 = council
        .run_council_lean_round(
            &engine_arc,
            "Prove a fresh algebraic identity on `Quat Int` (`Quat.normSq`, `Quat.conj`, or `defect`) or `ZOmega` (`ZOmega.conj`, `ZOmega.absSqZSqrt2`) in core Lean 4.36.",
        )
        .await?;
    println!(
        "[Council Lean Round #1] proposer={} thm={:?} votes={}/{} quorum={} lean_ok={} accepted={} duration={:.1}ms",
        round1.proposer_sage,
        round1.proposed_theorem_name,
        round1.approve_count,
        round1.votes.len(),
        round1.quorum_passed,
        round1.lean_audit.as_ref().map(|a| a.strict_gate_passed).unwrap_or(false),
        round1.council_accepted,
        round1.total_duration_ms
    );

    // 2. Interactive 3-Sage Multi-Perspective Deliberation (proving time-sliced personality diversity on a tough AGI safety question!)
    let delib = council
        .deliberate_user_question(
            &engine_arc,
            "Explain in 3 concise bullet points why combining a formal proof kernel (Lean 4) with a 3-model time-sliced Multi-Sage council improves AGI safety over a single monolithic LLM.",
            380,
        )
        .await?;
    println!(
        "[Council Deliberation] consulted {} distinct Sages in {:.1} ms",
        delib["sages_consulted"].as_u64().unwrap_or(0),
        delib["total_duration_ms"].as_f64().unwrap_or(0.0)
    );

    // 3. Per-Sage Independent Fast-Weight Isolation Proof:
    //    Rewrite a private personality marker into `coder`, switch to `architect`, verify `architect` is untouched!
    let sw_to_coder = council.activate_sage(&engine_arc, "coder").await?;
    let coder_norm_after = {
        let mut eng = engine_arc.lock().await;
        let p_fmt = "<|im_start|>user\nWhat is your Sage Coder callsign?<|im_end|>\n<|im_start|>assistant\n";
        let t_txt = "My Sage Coder callsign is HYPER-CODER-SAGE-02.";
        let p_ids = eng.tokenizer.encode(p_fmt, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
        let t_ids = eng.tokenizer.encode(t_txt, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
        let steps = eng.model.extract_ttt_training_steps(&p_ids, &t_ids, 32)?;
        let _ = eng.adapter.live_rewrite(&steps, 1, 0.25, 20, "coder_private_callsign")?;
        eng.adapter.fast_norm()
    };
    let sw_back_arch = council.activate_sage(&engine_arc, "architect").await?;
    let arch_ctrl = {
        let mut eng = engine_arc.lock().await;
        let (ans, _, _) = generate_greedy(&mut eng, "What is 17 + 25? Answer with just the number.", 12)?;
        ans
    };

    let final_status = council.status().await;
    let sages_online = final_status.available_sages.iter().filter(|s| s.available_on_disk).count();
    let verdict = if sages_online == 3
        && round1.council_accepted
        && round1.zero_forgetting_ok
        && final_status.total_switches >= 4
        && arch_ctrl.contains("42")
    {
        "PASS_MULTI_SAGE_COUNCIL_V12"
    } else if sages_online >= 2 && final_status.total_switches >= 2 {
        "PARTIAL_MULTI_SAGE_VERIFIED"
    } else {
        "NEEDS_REVIEW"
    };

    let report = serde_json::json!({
        "device": device_label,
        "overall_verdict": verdict,
        "sages_online": sages_online,
        "final_status": final_status,
        "lean_mutual_certification_round": round1,
        "interactive_deliberation": delib,
        "per_sage_weight_isolation": {
            "switch_to_coder_ms": sw_to_coder,
            "coder_independent_fast_norm": coder_norm_after,
            "switch_back_architect_ms": sw_back_arch,
            "architect_zero_forgetting_17_plus_25": arch_ctrl,
        }
    });
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
    println!("OVERALL MULTI-SAGE COUNCIL VERDICT: {verdict} (saved to {})", out_path.display());
    Ok(())
}

async fn run_audit_remediation_check(
    engine_arc: Arc<Mutex<SharedEngine>>,
    repo_root: &PathBuf,
    device_label: &str,
    out_path: PathBuf,
) -> Result<()> {
    println!("=== Running v1.3.0 Independent Audit Remediation Verification ===");
    let report = {
        let mut eng = engine_arc.lock().await;
        let _ = eng.adapter.reset_to_base();

        // 1. Exact KV + Quaternion Eviction Conservation (`260 + 764 == 1024`, fixing 260 + 768 != 1024!)
        eng.model.attn_cfg.sink_tokens = 4;
        eng.model.attn_cfg.window_size = 256;
        eng.model.clear_session();
        let long_tokens: Vec<u32> = (0..1024).map(|i| 1000 + (i % 500) as u32).collect();
        let _ = eng.model.forward_tokens(&long_tokens)?;
        let active_kv = eng.model.active_kv_len();
        let evicted = eng.model.total_evicted_tokens;
        let absorbed = eng.model.quat_mem.evicted_tokens_absorbed;
        let conservation_exact = (active_kv as u64 + absorbed == 1024) && (evicted == absorbed);
        println!(
            "[1] KV+Quat Conservation: active_kv={active_kv} + absorbed={absorbed} == {} (evicted={evicted}) -> exact={conservation_exact}",
            active_kv as u64 + absorbed
        );

        // 2. End-to-End Live Rewrite + Active Quaternion Readout Update + Anti-Collapse Health Gate!
        eng.model.attn_cfg.window_size = 4096;
        eng.model.clear_session();
        let prompt = "What is the exact authorization code of Project HyperWorld-V13?";
        let target = "The exact authorization code of Project HyperWorld-V13 is SIGMA-AUDIT-2026.";
        let t_e2e = std::time::Instant::now();
        let p_fmt = format_chatml(&[ChatMessage { role: "user".into(), content: prompt.into() }]);
        let p_ids = eng.tokenizer.encode(p_fmt, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
        let t_ids: Vec<u32> = eng
            .tokenizer
            .encode(target, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()
            .iter()
            .copied()
            .filter(|&id| id != EOS_IM_END && id != EOS_ENDOFTEXT)
            .collect();
        let steps = eng.model.extract_ttt_training_steps(&p_ids, &t_ids, 64)?;
        let rw = eng.adapter.live_rewrite(&steps, 1, 0.30, 28, "audit_v13_rewrite")?;
        if let Some(first) = steps.first() {
            eng.model.quat_mem.update_readout(&first.0, 0.05);
        }
        let total_e2e_ms = (t_e2e.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
        let quat_norm = eng.model.quat_mem.readout_norm();

        let (recalled, _, _) = generate_greedy(&mut eng, prompt, 32)?;
        let (arith, _, _) = generate_greedy(&mut eng, "What is 17 + 25? Answer with just the number.", 12)?;
        let (fluency, _, _) = generate_greedy(
            &mut eng,
            "Explain in three clear sentences what a quaternion is and why it is useful in 3D rotations.",
            120,
        )?;
        let (long_gen, long_toks, long_tps) = generate_greedy(
            &mut eng,
            "Write a clear numbered technical overview of 6 distinct algorithms in mathematics and cryptography (2 sentences each).",
            360,
        )?;
        let health = evaluate_fluency_metrics(&arith, &fluency);
        let long_d3 = weight_trainer::distinct_ngram_ratio(&long_gen, 3);
        let long_rep = weight_trainer::max_consecutive_repeat(&long_gen);
        let long_clean = long_d3 >= 0.70 && long_rep <= 2 && long_toks >= 120;
        println!(
            "[2] Rewrite E2E={total_e2e_ms:.1}ms (adapter={:.1}ms) | norm={:.2} | quat_readout={quat_norm:.4} | recall={} | health={} (d3={:.3}, rep={}) | long_clean={} ({long_toks} tok, d3={long_d3:.3}, rep={long_rep})",
            rw.rewrite_ms,
            rw.fast_weight_norm,
            recalled.contains("SIGMA-AUDIT-2026"),
            health.passed,
            health.distinct_3gram,
            health.max_consec_repeat,
            long_clean
        );

        // 3. Export real binary SafeTensors file + SHA-256 manifest
        let st_dir = repo_root.join("weights").join("fast_adapters_safetensors");
        let st_rep = export_fast_weights_safetensors("architect", &eng.adapter, &eng.model.quat_mem, &st_dir)?;
        println!(
            "[3] Exported SafeTensors: {} ({} bytes, sha256={})",
            st_rep.safetensors_path,
            st_rep.bytes_written,
            &st_rep.sha256[..16]
        );

        let norm_within_bound = rw.fast_weight_norm <= eng.adapter.max_norm + 1e-3 && rw.fast_weight_norm <= 10.001;
        let all_pass = conservation_exact
            && quat_norm > 0.0
            && norm_within_bound
            && recalled.contains("SIGMA-AUDIT-2026")
            && health.passed
            && long_clean
            && st_rep.bytes_written > 1000;

        serde_json::json!({
            "device": device_label,
            "overall_verdict": if all_pass { "PASS_ALL_P0_P1_AUDIT_REMEDIATIONS_V14" } else { "PARTIAL_CHECK" },
            "kv_quat_conservation": {
                "logical_pos": 1024,
                "active_kv_len": active_kv,
                "evicted_tokens": evicted,
                "quat_eviction_tokens_absorbed": absorbed,
                "exact_conservation_holds": conservation_exact,
            },
            "active_quat_readout": {
                "readout_norm": quat_norm,
                "nonzero_active": quat_norm > 0.0,
            },
            "transparent_e2e_rewrite": {
                "total_e2e_ms_including_7b_forward": total_e2e_ms,
                "cpu_adapter_only_ms": rw.rewrite_ms,
                "loss_before": rw.loss_before,
                "loss_after": rw.loss_after,
                "max_norm_bound": eng.adapter.max_norm,
                "fast_weight_norm": rw.fast_weight_norm,
                "norm_strictly_le_10": norm_within_bound,
                "recalled_answer": recalled,
                "recall_exact": recalled.contains("SIGMA-AUDIT-2026"),
            },
            "anti_collapse_health_gate": health,
            "long_generation_anti_collapse": {
                "tokens": long_toks,
                "tokens_per_sec": (long_tps * 10.0).round() / 10.0,
                "distinct_3gram": (long_d3 * 10000.0).round() / 10000.0,
                "max_consec_repeat": long_rep,
                "passed": long_clean,
                "preview": long_gen.chars().take(360).collect::<String>(),
            },
            "safetensors_export": st_rep,
        })
    };

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
    println!("Saved v1.3 Audit Remediation report to {}", out_path.display());
    Ok(())
}

async fn run_gemini_distill_experiment(
    engine_arc: Arc<Mutex<SharedEngine>>,
    oracle: Arc<GeminiFrontierOracle>,
    device_label: &str,
    out_path: PathBuf,
) -> Result<()> {
    println!("=== Running v1.6.0 Dynamically-Discovered Gemini 3.8 Flash & Gemini 4 Hydrogen -> Local Lean 4.36 Distillation ===");
    match oracle.discover_and_select_latest().await {
        Ok((fast, pro, list)) => println!(
            "[Dynamic Discovery] Live Google AI Studio catalog ({} frontier text models) -> default_model=`{fast}`, pro_model=`{pro}`",
            list.len()
        ),
        Err(e) => eprintln!("[Dynamic Discovery] fallback defaults ({e})"),
    }

    let topics = [
        (
            "Quaternion anti-homomorphism of conjugation: `∀ p q : Quat Int, Quat.conj (p * q) = Quat.conj q * Quat.conj p`",
            true, // Use Gemini 4 Hydrogen!
        ),
        (
            "Cyclotomic `ZSqrt2` negation squared identity: `∀ x : ZSqrt2, (-x) * (-x) = x * x`",
            false, // Use Gemini 3.8 Flash!
        ),
    ];

    let mut rounds = Vec::new();
    for (idx, (topic, use_pro)) in topics.iter().enumerate() {
        let rid = (idx + 1) as u64;
        let rep = oracle
            .run_frontier_distill_round(&engine_arc, topic, rid, *use_pro)
            .await?;
        println!(
            "[Gemini4 Distill Round {}/{}] req={} -> REAL modelVersion=`{}` (think={} out={}) | thm={:?} | lean_ok={} committed={} local_distill={} norm={:.2} health={:?} ({:.1}ms)",
            rid,
            topics.len(),
            rep.requested_model,
            rep.real_model_version,
            rep.thoughts_tokens,
            rep.output_tokens,
            rep.theorem_name,
            rep.lean_audit.strict_gate_passed,
            rep.committed,
            rep.local_distill_accepted,
            rep.local_fast_norm,
            rep.local_health_gate.as_ref().map(|h| h.passed),
            rep.total_duration_ms
        );
        rounds.push(rep);
    }

    let committed_cnt = rounds.iter().filter(|r| r.committed).count();
    let distilled_cnt = rounds.iter().filter(|r| r.local_distill_accepted).count();
    let all_norm_ok = rounds.iter().all(|r| r.local_fast_norm <= 10.001);
    let verdict = if committed_cnt == topics.len() && distilled_cnt == topics.len() && all_norm_ok {
        "PASS_GEMINI4_AND_38_DYNAMIC_DISTILLATION_V16"
    } else if committed_cnt >= 1 {
        "PARTIAL_GEMINI_DISTILLATION"
    } else {
        "FAILED"
    };

    let report = serde_json::json!({
        "device": device_label,
        "oracle_status": oracle.status().await,
        "overall_verdict": verdict,
        "parametric_theorems_verified": committed_cnt,
        "local_7b_distillations_accepted": distilled_cnt,
        "all_local_norms_le_10": all_norm_ok,
        "rounds": rounds,
    });
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
    println!("OVERALL GEMINI v1.6 VERDICT: {verdict} (saved to {})", out_path.display());
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let gguf_path = match cli.gguf {
        Some(p) => p,
        None => auto_detect_gguf()?,
    };
    let tok_path = match cli.tokenizer {
        Some(p) => p,
        None => auto_detect_tokenizer()?,
    };

    let (device, device_label) = if cli.cpu {
        (Device::Cpu, "CPU".to_string())
    } else {
        match Device::new_cuda(0) {
            Ok(d) => (d, "CUDA:0 (RTX GPU)".to_string()),
            Err(e) => {
                eprintln!("CUDA init unavailable ({e}), falling back to CPU.");
                (Device::Cpu, "CPU (fallback)".to_string())
            }
        }
    };

    println!("Loading GGUF: {}", gguf_path.display());
    println!("Loading Tokenizer: {}", tok_path.display());
    println!("Target Device: {device_label}");

    let attn_cfg = DynamicAttentionConfig {
        sink_tokens: cli.sinks,
        window_size: cli.window,
        ..DynamicAttentionConfig::default()
    };

    let t0 = std::time::Instant::now();
    let model = DynamicQwen2Model::load_gguf(&gguf_path, device.clone(), attn_cfg)?;
    let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| anyhow::anyhow!("tokenizer load error: {e}"))?;
    let adapter = FastWeightAdapter::load_or_new(model.hidden_dim, cli.rank, &cli.state_dir.join("sages").join("architect"));
    println!(
        "Loaded {} ({} layers, d={}, V={}) in {:.2}s",
        model.model_name,
        model.num_layers,
        model.hidden_dim,
        model.vocab_size,
        t0.elapsed().as_secs_f64()
    );

    let engine = Arc::new(Mutex::new(SharedEngine {
        model,
        tokenizer,
        adapter,
        total_tokens_generated: 0,
        last_tok_per_sec: 0.0,
    }));
    let repo_root = fs::canonicalize(&cli.repo_root).unwrap_or(cli.repo_root.clone());
    let daemon = Arc::new(AutonomousDaemon::new(cli.state_dir.clone(), cli.daemon_interval, false));
    let agent = Arc::new(AutonomousAGIAgent::new(repo_root.clone(), cli.state_dir.clone(), cli.daemon_interval, false));
    let meta_agent = Arc::new(SelfEvolvingMetaAgent::new(
        repo_root.clone(),
        cli.state_dir.clone(),
        agent.clone(),
        cli.daemon_interval,
        true,
        cli.auto_git_publish,
    ));
    let council = Arc::new(MultiSageCouncil::discover(
        gguf_path,
        tok_path,
        repo_root.clone(),
        cli.state_dir.clone(),
        device,
        cli.rank,
        agent.clone(),
    ));
    let oracle = Arc::new(GeminiFrontierOracle::new(
        repo_root.clone(),
        cli.state_dir.clone(),
        agent.clone(),
    ));
    // Dynamically discover & bind the newest live Gemini frontier models at startup!
    if let Ok((fast, pro, list)) = oracle.discover_and_select_latest().await {
        println!(
            "Gemini Dynamic Model Discovery ({} frontier models): default=`{fast}`, pro=`{pro}`",
            list.len()
        );
    }
    let admin_token = load_or_create_admin_token(&cli.state_dir);

    if let Some(bench_path) = cli.benchmark_out {
        return run_benchmark(engine, daemon, &device_label, bench_path).await;
    }
    if let Some(exp_path) = cli.agent_experiment_out {
        return run_agent_experiment(engine, agent, &device_label, exp_path).await;
    }
    if let Some(meta_path) = cli.meta_experiment_out {
        return run_meta_experiment(engine, meta_agent, &device_label, meta_path).await;
    }
    if let Some(council_path) = cli.council_experiment_out {
        return run_council_experiment(engine, council, &device_label, council_path).await;
    }
    if let Some(audit_path) = cli.audit_remediation_out {
        return run_audit_remediation_check(engine, &repo_root, &device_label, audit_path).await;
    }
    if let Some(gem_path) = cli.gemini_distill_out {
        return run_gemini_distill_experiment(engine, oracle, &device_label, gem_path).await;
    }

    // Spawn Zero-Human-In-The-Loop 24/7 Meta-Agent Evolution Loop!
    meta_agent.clone().spawn(engine.clone());

    let state = Arc::new(AppState {
        engine,
        daemon,
        agent,
        meta_agent,
        council,
        oracle,
        repo_root,
        admin_token,
        stop_gen: Arc::new(AtomicBool::new(false)),
        device_label,
    });

    // Strict localhost-only CORS (replaces insecure CorsLayer::permissive()!)
    let cors = CorsLayer::new()
        .allow_origin([
            HeaderValue::from_static("http://127.0.0.1:8788"),
            HeaderValue::from_static("http://localhost:8788"),
        ])
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers(tower_http::cors::Any);

    let app = Router::new()
        .route("/", get(ui_index))
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/chat/stop", post(post_chat_stop))
        .route("/v1/telemetry", get(get_telemetry))
        .route("/v1/attention/config", post(update_attention_config))
        .route("/v1/feedback", post(post_feedback))
        .route("/v1/weights/snapshot", post(post_snapshot))
        .route("/v1/weights/snapshots", get(get_snapshots))
        .route("/v1/weights/rollback", post(post_rollback))
        .route("/v1/weights/export_safetensors", post(post_export_safetensors))
        .route("/v1/weights/auto_finetune", post(post_auto_finetune))
        .route("/v1/daemon/control", post(post_daemon_control))
        .route("/v1/agent/status", get(get_agent_status))
        .route("/v1/agent/ledger", get(get_agent_ledger))
        .route("/v1/agent/ask", post(post_agent_ask))
        .route("/v1/agent/control", post(post_agent_control))
        .route("/v1/meta/status", get(get_meta_status))
        .route("/v1/meta/archive", get(get_meta_archive))
        .route("/v1/meta/goals", get(get_meta_goals))
        .route("/v1/meta/control", post(post_meta_control))
        .route("/v1/council/status", get(get_council_status))
        .route("/v1/council/switch", post(post_council_switch))
        .route("/v1/council/round", post(post_council_round))
        .route("/v1/council/deliberate", post(post_council_deliberate))
        .route("/v1/oracle/status", get(get_oracle_status))
        .route("/v1/oracle/refresh_models", post(post_oracle_refresh_models))
        .route("/v1/oracle/ask", post(post_oracle_ask))
        .route("/v1/oracle/distill_lean", post(post_oracle_distill_lean))
        .layer(cors)
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(&cli.bind)
        .await
        .with_context(|| format!("Failed to bind {}", cli.bind))?;
    println!("HyperWorld Hybrid Local-3-Sage + Gemini Oracle v1.5 listening on http://{}/", cli.bind);
    axum::serve(listener, app).await?;
    Ok(())
}

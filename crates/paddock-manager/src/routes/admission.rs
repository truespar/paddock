//! ── VRAM admission: an oversubscribed card must be IMPOSSIBLE ───────────────
//! Windows WDDM lets cudaMalloc past dedicated VRAM by paging into system RAM,
//! which froze the whole box when gemma (39.6 GiB planned) loaded beside qwen
//! (23.6 GiB resident) on a 48 GB card. Every spawn path
//! prices itself here before launching: exact weights bytes + a conservative
//! floor for state/KV/scratch, against total minus the fleet's own ledgers.
//! Refusal is honest and names who holds what. The engine carries its own
//! last-line gate too; this one exists so the user hears "no" in the UI
//! instead of feeling it as a frozen desktop.

use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};

use super::AppState;

/// state/KV/scratch floor beyond weights - deliberately conservative (real
/// serving needs more; the engine's gate + pool sizing handle the rest).
pub(super) const ADMIT_FLOOR: u64 = 2 << 30;
/// desktop/compositor + driver slack that is never ours to take.
pub(super) const ADMIT_MARGIN: u64 = 1 << 30;

/// One endpoint whose stop would give the refused start its bytes back.
#[derive(serde::Serialize)]
pub(super) struct EvictCandidate {
    port: u16,
    /// the human name every UI surface shows ("Qwen 3.5 9B")
    display: Option<String>,
    /// bytes admission counts back the moment it stops - its budget grant or
    /// live ledger, whichever admission was charging
    frees: u64,
    /// bytes of weights a later restart would reload (the llama-swap
    /// eviction-cost lesson: a small fast-loading model yields first)
    restore_cost: Option<u64>,
}

/// The actionable half of a refusal (layer 2 of the vram-budget plan): which
/// stops would make the start fit. The UI turns this into "Stop X and
/// start?"; the caller's explicit yes comes back as the `evict` list.
#[derive(serde::Serialize)]
pub(super) struct EvictionOffer {
    /// bytes the refused start needs unclaimed
    need: u64,
    /// bytes unclaimed right now
    residual: u64,
    /// unpinned running endpoints on this device, cheapest-to-restore first
    candidates: Vec<EvictCandidate>,
    /// minimal prefix of `candidates` whose stop makes it fit; empty = even
    /// stopping every unpinned model would not (pick a smaller quant)
    plan: Vec<u16>,
}

/// A refusal with its offer. `message` alone still tells the whole story in
/// text (logs, CLI, the download chip); `eviction` is the structured form
/// the Studio's confirm dialog is built from.
pub(super) struct AdmissionRefusal {
    pub(super) message: String,
    eviction: Option<EvictionOffer>,
}

/// Build a refusal's offer: candidates cheapest-to-restore first (the
/// llama-swap `evict_costs` ordering - a small fast-reloading model yields
/// before a 30 GB one), plus the minimal greedy prefix whose stop covers
/// `need`. An empty plan = even stopping everything unpinned wouldn't fit.
pub(super) fn eviction_offer(
    mut candidates: Vec<EvictCandidate>,
    residual: u64,
    need: u64,
) -> EvictionOffer {
    candidates.sort_by_key(|c| c.restore_cost.unwrap_or(c.frees));
    let mut plan = Vec::new();
    let mut freed = 0u64;
    for c in &candidates {
        if residual + freed >= need {
            break;
        }
        plan.push(c.port);
        freed += c.frees;
    }
    if residual + freed < need {
        plan.clear();
    }
    EvictionOffer {
        need,
        residual,
        candidates,
        plan,
    }
}

/// The 507 the handlers answer with on refusal.
pub(super) fn admission_refused(r: AdmissionRefusal) -> Response {
    let mut err = serde_json::json!({"type": "insufficient_vram", "message": r.message});
    if let Some(ev) = r.eviction {
        err["eviction"] = serde_json::to_value(ev).unwrap_or(serde_json::Value::Null);
    }
    (
        StatusCode::INSUFFICIENT_STORAGE,
        Json(serde_json::json!({ "error": err })),
    )
        .into_response()
}

/// Execute a caller-approved eviction plan: drain-stop each named endpoint.
/// All-or-nothing validation first - the caller said yes to a SPECIFIC plan,
/// so a pinned or already-gone port refuses the whole action rather than
/// stopping a subset the user never confirmed. Stops run outside the
/// admission gate (drains take seconds); the admission that follows re-reads
/// the world, so a raced grant just yields a fresh refusal + fresh offer.
pub(super) async fn perform_evictions(state: &Arc<AppState>, ports: &[u16]) -> Result<(), String> {
    if ports.is_empty() {
        return Ok(());
    }
    let views = state.supervisor.list().await;
    for &p in ports {
        let Some(v) = views.iter().find(|v| v.port == p) else {
            return Err(format!(
                "evict: port {p} is not running (already stopped?) - retry the start"
            ));
        };
        if v.pinned {
            let name = v
                .display
                .clone()
                .or_else(|| v.model.clone())
                .unwrap_or_else(|| format!("port {p}"));
            return Err(format!(
                "evict: {name} (port {p}) is pinned and never yields - unpin it first, or stop something else"
            ));
        }
    }
    for &p in ports {
        state
            .supervisor
            .stop(p, 30_000)
            .await
            .map_err(|e| format!("evict: stopping port {p} failed: {e}"))?;
        // The collector observing this death cannot tell a clean stop from a
        // crash - the route can, so it stamps the lifecycle band.
        let _ = state.db.stamp_end_cause(p, "stopped");
        tracing::info!(port = p, "evicted (drain-stopped) to make room for a start");
    }
    Ok(())
}

/// What admission needs to know about the start being priced.
pub(super) struct AdmitReq<'a> {
    pub(super) on_demand: bool,
    pub(super) model: &'a str,
    pub(super) artifact: Option<&'a str>,
    pub(super) gpu_pin: Option<&'a str>,
    /// Same-port takeover: the incumbent drains first, so its grant/ledger
    /// counts as available.
    pub(super) freeing_port: Option<u16>,
    /// The endpoint's own configured `vram_budget` (bytes) - a verbatim start
    /// of an existing file, or an operator's explicit grant: admit exactly
    /// this, never compute a new one.
    pub(super) fixed_need: Option<u64>,
    /// The grant envelope (spec fields; the runner's own defaults otherwise).
    pub(super) max_batch: Option<usize>,
    pub(super) max_ctx: Option<usize>,
    /// The KV class the endpoint asks for: `Some(true)` fp8, `Some(false)`
    /// f16, `None` = auto/absent, which the runner serves at the family's
    /// own default - priced from the catalog row's `kv_default` (KV8 for
    /// every generative family but three, since 2026-10-04). Pricing auto at
    /// f16 charged KV8 endpoints twice the pool they draw.
    pub(super) fp8_kv: Option<bool>,
    /// Endpoint arms the prefix-cache tier: device staging goes resident for
    /// as long as it is armed. Admission has to price it for the same reason
    /// it prices speculation - a start admitted on arithmetic the runner does
    /// not use is a start that then cannot seat what it was promised.
    pub(super) offload_ram_bytes: Option<u64>,
    /// Endpoint speculates: a drafter goes resident and the verify plane
    /// widens. Admission has to price it, or it admits a spawn on arithmetic
    /// the runner will then exceed - and the whole point of this guard is that
    /// a start either fits or is refused, never OOMs.
    pub(super) spec: bool,
    /// Endpoint serves vision/audio: the mmproj tower goes resident. Same
    /// reason as `spec` - the supervisor drops the mmproj when the spec says
    /// `vision: false`, so charging it unconditionally refused starts that
    /// would have fit.
    pub(super) vision: bool,
    /// A split-tower model's audio tower (`spec.audio`; absent = the
    /// catalog default) - priced by the same rule the supervisor serves by.
    pub(super) audio: Option<bool>,
    /// `max_ctx` is the catalog's TARGET, not a choice anyone made (the start
    /// left it unset and `pin_envelope` filled it): shrink it onto what the
    /// card backs instead of pricing it verbatim. Never set for an explicit
    /// window - a typed number is the operator's, and is priced as asked.
    pub(super) fit_ctx: bool,
    /// The config file starts as it is written: cards it does not name cannot
    /// be filled in for it.
    pub(super) verbatim: bool,
}

/// What admission hands back: the budget grant (MiB), and for a start whose
/// window was the catalog target, the window it fitted that target down to.
#[derive(Debug, Default)]
pub(super) struct Admitted {
    pub(super) grant: Option<u64>,
    pub(super) max_ctx: Option<usize>,
    /// The cards a split model was given, for a start that named none.
    pub(super) gpu: Option<String>,
}

impl Admitted {
    /// Fill what the spec left open: an explicit budget was admitted verbatim
    /// and keeps its value; a fitted window replaces the target it came from.
    pub(super) fn apply(self, spec: &mut crate::supervisor::SpawnSpec) {
        if spec.vram_budget.is_none() {
            spec.automatic_budget = self.grant;
        }
        spec.vram_budget = spec.vram_budget.or(self.grant);
        if let Some(ctx) = self.max_ctx {
            spec.max_ctx = Some(ctx);
        }
        spec.gpu = spec.gpu.take().or(self.gpu);
    }
}

/// The Studio's context ladder (`CTX_STEPS` in studio/src/lib/ctx-ladder.ts).
/// A defaulted window lands on one of these rungs, so a CLI/API start and the
/// form pick the same number for the same card.
pub(super) const CTX_STEPS: [u64; 7] = [4096, 8192, 16384, 32768, 65536, 131072, 262144];

/// Fit a DEFAULTED window to the card (decided 2026-10-04: "fit-aware long
/// ctx" - the catalog names a target, e.g. the full 262K at 4 slots, and the
/// card decides how much of it is real). The target when it fits at this
/// concurrency, else the largest ladder rung under it that does, else the
/// exact page-aligned window the smallest rung's pool backs - the form's
/// fallback too. `price(ctx)` is the caller's own estimate at that window, so
/// the pick and the grant come out of one calculation (and the dense spec
/// plane, which scales with the window, is re-priced at every step). When
/// nothing fits the target's price comes back unchanged for the refusal.
pub(super) fn fit_window(
    target: u64,
    price: impl Fn(u64) -> paddock_estimator::Estimate,
) -> (u64, paddock_estimator::Estimate) {
    let fits = |e: &paddock_estimator::Estimate, ctx: u64| {
        !matches!(e.fit, paddock_estimator::Fit::DoesNotFit { .. }) && e.max_ctx >= ctx
    };
    let at_target = price(target);
    if fits(&at_target, target) {
        return (target, at_target);
    }
    let mut smallest = None;
    for &rung in CTX_STEPS.iter().rev().filter(|&&r| r < target) {
        let e = price(rung);
        if fits(&e, rung) {
            return (rung, e);
        }
        smallest = Some(e);
    }
    if let Some(e) = smallest
        .filter(|e| !matches!(e.fit, paddock_estimator::Fit::DoesNotFit { .. }) && e.max_ctx >= 16)
    {
        let ctx = e.max_ctx;
        let e = price(ctx);
        if fits(&e, ctx) {
            return (ctx, e);
        }
    }
    (target, at_target)
}

/// An endpoint's `kv_cache_dtype` as admission reads it: `Some(true)` fp8,
/// `Some(false)` an explicit exact class, `None` auto/absent (the family
/// default - see `AdmitReq::fp8_kv`).
pub(super) fn kv_ask(v: Option<&str>) -> Option<bool> {
    match v {
        Some("fp8_e4m3" | "fp8") => Some(true),
        Some("f16" | "bf16" | "f32") => Some(false),
        _ => None,
    }
}

/// The runner's own config defaults (`paddock-runner/src/config.rs`). They
/// live here as named constants because admission PRICES against them and the
/// config file is then written with them - two uses that must agree, and used
/// to agree only by both spelling `4096` and `32` inline.
pub(super) const RUNNER_DEFAULT_MAX_CTX: usize = 4096;
pub(super) const RUNNER_DEFAULT_MAX_BATCH: usize = 32;

/// Write the envelope the budget was priced at into the spec, so the config
/// file carries both numbers.
///
/// A `vram_budget` means nothing on its own: it is the answer to "how much does
/// this model need at this max_ctx x max_batch, with this KV width and this
/// spec policy". The file used to record only the answer, leaving the question
/// to defaults in another crate - so the budget and the envelope it was
/// computed for were coupled at a distance, across a process boundary, with
/// only one of the two written down. That is also why a hand-edit of max_ctx
/// silently invalidates the budget with nothing to notice it.
///
/// Only fills what is absent: an explicit choice (CLI flag, Studio form, or a
/// hand-edited file on a verbatim start) always wins. True when the window
/// was filled here - the catalog's target, which admission then fits to the
/// card (`AdmitReq::fit_ctx`).
pub(super) fn pin_envelope(
    spec: &mut crate::supervisor::SpawnSpec,
    registry: &crate::registry::Registry,
) -> bool {
    // An image lane has no envelope to pin: nothing is priced per token or
    // per slot, and the runner reads neither key for it.
    if crate::estimate::is_image_lane(registry, &spec.model) {
        return false;
    }
    let (ctx, batch) = registry.default_envelope(&spec.model, spec.artifact.as_deref());
    let defaulted = spec.max_ctx.is_none();
    spec.max_ctx.get_or_insert(ctx);
    spec.max_batch.get_or_insert(batch);
    // `spec` is deliberately not pinned here. The Studio form writes an
    // explicit value for every model that can speculate (its capability
    // gate hides the control - and omits the key - for the rest), so a
    // blind "on" pin only ever manufactured the key on non-speculative
    // models, where it is a claim the engine cannot honor: the spec
    // pre-flight then refused the start (granite-4.1 showed this) and the
    // legacy heal had to warn it away. Absent is the honest spelling for
    // "the engine decides per capability".
    defaulted
}

/// Is this endpoint's `spec` key anything but off? Matches the runner's
/// parser (crate spec_policy) on the values that mean "do not speculate";
/// absent means the engine's default, which speculates where it can.
pub(super) fn spec_wanted(v: Option<&str>) -> bool {
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("off" | "false" | "no" | "none" | "0")
    )
}

impl<'a> AdmitReq<'a> {
    pub(super) fn for_spec(
        spec: &'a crate::supervisor::SpawnSpec,
        freeing_port: Option<u16>,
    ) -> Self {
        Self {
            on_demand: spec.on_demand(),
            model: &spec.model,
            artifact: spec.artifact.as_deref(),
            gpu_pin: spec.gpu.as_deref(),
            freeing_port,
            fixed_need: spec.vram_budget.map(|mib| mib << 20),
            max_batch: spec.max_batch,
            max_ctx: spec.max_ctx,
            fp8_kv: kv_ask(spec.kv_cache_dtype.as_deref()),
            offload_ram_bytes: spec
                .kv_offload
                .as_ref()
                .filter(|k| k.enabled && k.ram_gb > 0.0)
                .map(|k| (k.ram_gb * (1u64 << 30) as f64) as u64),
            spec: spec_wanted(spec.spec_policy.as_deref()),
            // absent = on, matching `supervisor.rs`, which drops the mmproj
            // only on an explicit `Some(false)`
            vision: spec.vision != Some(false),
            audio: spec.audio,
            fit_ctx: false,
            verbatim: false,
        }
    }
}

/// What is claimed on one card, and by whom.
struct Claims {
    committed: u64,
    holders: Vec<(u16, u64)>,
    cands: Vec<EvictCandidate>,
}

impl Claims {
    /// Committed VRAM on this device: running endpoints (supervisor table ∪
    /// admin enumeration, joined with the §9 reconciler ledgers) plus ports
    /// whose spawn is still in flight - a record lands only after the health
    /// gate, so a 30B loading for a minute is otherwise invisible and a
    /// second start during the load would re-sell its bytes.
    async fn on(
        state: &Arc<AppState>,
        snap: &crate::telemetry::GpuSnapshot,
        views: &[crate::supervisor::RunnerView],
        sel: u32,
        freeing_port: Option<u16>,
    ) -> Self {
        let single_gpu = snap.gpus.len() <= 1;
        // a split model holds memory on every card it lists
        let pins = |p: &str, on: u32| crate::cards::named(p, snap).contains(&on);
        let recon = state.recon.borrow().clone();
        let recon: Option<&crate::telemetry::Reconciliation> = recon.as_ref().as_ref();
        let mut committed: u64 = 0;
        let mut holders: Vec<(u16, u64)> = Vec::new();
        let mut cands: Vec<EvictCandidate> = Vec::new();
        for v in views {
            if Some(v.port) == freeing_port {
                continue; // a takeover drains this one first - its VRAM comes back
            }
            let rv = recon.and_then(|r| r.runners.iter().find(|r| r.port == v.port));
            // device attribution: NVML's per-process view when it has one, else
            // the endpoint's own GPU pin; a single-GPU box counts the
            // WDDM-unattributable too
            let on_device = rv.and_then(|rv| rv.sits_on(sel)).unwrap_or_else(|| {
                let pin = v.config.as_ref().and_then(|c| c.gpu.as_deref());
                single_gpu || pin.is_some_and(|p| pins(p, sel))
            });
            if !on_device {
                continue;
            }
            let dynamic = tokio::time::timeout(
                std::time::Duration::from_secs(1),
                paddock_admin::client::AdminClient::new(v.port).config_status(),
            )
            .await
            .ok()
            .and_then(Result::ok)
            .and_then(|s| s.residency_reservation(v.pid));
            if dynamic == Some(0) {
                continue;
            }
            let budget = dynamic.unwrap_or_else(|| {
                state
                    .supervisor
                    .config_vram_budget(v.port)
                    .map(|mib| mib << 20)
                    .unwrap_or(0)
            });
            let ledger = rv.and_then(|rv| rv.self_mem_a_card()).unwrap_or(0);
            let held = budget.max(ledger);
            committed += held;
            if held > 0 {
                holders.push((v.port, held));
                // stoppable = a refusal's eviction candidate (§10.1: pinned never
                // yields; the offer only ever names what a stop actually frees)
                if !v.pinned {
                    cands.push(EvictCandidate {
                        port: v.port,
                        display: v.display.clone().or_else(|| v.model.clone()),
                        frees: held,
                        restore_cost: v.model.as_deref().and_then(|m| {
                            crate::estimate::resolve_weight_bytes_for(state, m, None)
                        }),
                    });
                }
            }
        }
        for port in state.supervisor.spawning_ports() {
            if Some(port) == freeing_port || views.iter().any(|v| v.port == port) {
                continue; // already counted above
            }
            // mid-spawn: on a multi-GPU box trust the file's own pin; the config
            // was written before launch, so the budget (when granted) is there
            if !single_gpu {
                let pinned_here = state
                    .supervisor
                    .spec_from_config_file(&state.supervisor.server_config_path(port))
                    .ok()
                    .and_then(|s| s.gpu)
                    .is_some_and(|p| pins(&p, sel));
                if !pinned_here {
                    continue;
                }
            }
            let held = state
                .supervisor
                .config_vram_budget(port)
                .map(|mib| mib << 20)
                .unwrap_or(0);
            committed += held;
            if held > 0 {
                holders.push((port, held));
            }
        }
        Self {
            committed,
            holders,
            cands,
        }
    }

    fn residual(&self, total: u64) -> u64 {
        total
            .saturating_sub(self.committed)
            .saturating_sub(ADMIT_MARGIN)
    }

    /// Who holds what, for a refusal.
    fn spoken(&self, views: &[crate::supervisor::RunnerView]) -> String {
        let who: Vec<String> = self
            .holders
            .iter()
            .map(|(p, held)| {
                let name = views
                    .iter()
                    .find(|v| v.port == *p)
                    .and_then(|v| v.display.clone().or_else(|| v.model.clone()))
                    .unwrap_or_else(|| format!("port {p}"));
                format!("{name} (port {p}) holds {:.1} GiB", gib(*held))
            })
            .collect();
        if who.is_empty() {
            "other programs hold the rest".to_string()
        } else {
            who.join(", ")
        }
    }
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// Refuse a start that cannot fit beside the fleet, and compute the
/// `vram_budget` grant (MiB) the endpoint's config file gets. The arithmetic
/// is budget-first: committed = Σ over
/// running AND mid-spawn endpoints of max(configured budget, live ledger) -
/// deterministic where budgets exist, honest where only the ledger does.
/// Ok(None) = admitted without a grant (bypass, no NVML view, unresolvable
/// model, unprobeable file, or a caller-fixed budget): the runner then sizes
/// free-at-load and its ledger carries the accounting, as before budgets.
/// Err = the honest refusal, carrying the eviction offer when stopping
/// something would help.
pub(super) async fn vram_admission(
    state: &Arc<AppState>,
    req: AdmitReq<'_>,
) -> Result<Admitted, AdmissionRefusal> {
    // This starts only an API listener. The runner admits the actual serving
    // envelope against fresh device/host availability on EACH cold load.
    if req.on_demand {
        return Ok(Admitted::default());
    }
    // loud escape hatch for benches/experts - default is the hard no
    if std::env::var_os("PADDOCK_ALLOW_VRAM_OVERCOMMIT").is_some() {
        tracing::warn!(model = %req.model, "VRAM admission BYPASSED (PADDOCK_ALLOW_VRAM_OVERCOMMIT)");
        return Ok(Admitted::default());
    }
    // one admission at a time: two concurrent starts must not both price
    // themselves against the same residual
    // Caller holds admission until its launch finishes (including failures).
    if state.readiness.backend == "metal" {
        return metal_admission(state, req).await;
    }
    let snap = state.gpu.latest();
    if !snap.available || snap.gpus.is_empty() {
        return Ok(Admitted::default()); // no NVML view - nothing honest to refuse on
    }
    if let Some((model, artifact)) = split_artifact(state, &req) {
        return split_admission(state, req, &snap, model, artifact).await;
    }
    // resolve a pin (UUID or ordinal) to an NVML index
    let resolve_pin = |p: &str| {
        snap.gpus
            .iter()
            .find(|g| g.uuid.as_deref() == Some(p))
            .map(|g| g.index)
            .or_else(|| p.parse::<u32>().ok())
    };
    // A model that fits one card, dealt over several because someone asked
    // for it: no row says what a part of it holds, so there is nothing honest
    // to refuse on or to grant. The runner sizes each card from what is free
    // on it.
    if req.gpu_pin.is_some_and(|p| p.contains(',')) {
        tracing::info!(model = %req.model, gpu = ?req.gpu_pin, "VRAM admission leaves a model split over GPUs to the runner's own sizing");
        return Ok(Admitted::default());
    }
    let sel = req.gpu_pin.and_then(resolve_pin).unwrap_or(0);
    let Some(total) = snap
        .gpus
        .iter()
        .find(|g| g.index == sel)
        .and_then(|g| g.mem_total)
    else {
        return Ok(Admitted::default());
    };
    let views = state.supervisor.list().await;
    let claims = Claims::on(state, &snap, &views, sel, req.freeing_port).await;
    let residual = claims.residual(total);

    let others = claims.spoken(&views);
    let cands = claims.cands;

    // A verbatim start brings its own budget: that number is the ask, and it
    // has to clear two bars, not one.
    //
    // Bar 1, here: does the number fit beside the fleet.
    if let Some(need) = req.fixed_need
        && need > residual
    {
        tracing::warn!(model = %req.model, need, residual, total, "VRAM admission refused a start (configured budget over residual)");
        return Err(AdmissionRefusal {
            message: format!(
                "won't fit: this endpoint's configured vram_budget is {:.1} GiB but only {:.1} GiB of the card's {:.1} GiB is unclaimed - {}. Stop a model first, or lower vram_budget in the config file.",
                gib(need),
                gib(residual),
                gib(total),
                others,
            ),
            eviction: Some(eviction_offer(cands, residual, need)),
        });
    }
    // Bar 2 is the pricing block below, entered with the BUDGET standing in
    // for free VRAM. It used to `return Ok(None)` right here, which asked
    // only "does this number fit on the card" and never "can this number
    // serve this model at this envelope" - so a config could be admitted
    // and then refused by the runner's own planner a minute into the load,
    // with a wall of arithmetic instead of a manager-side explanation.
    // Measured: a 47.0 GiB budget on a 48 GiB card admitted a 27B at
    // 4096x32 that the runner then refused (needs 8.00 GiB of KV, 3.70
    // fits). The budget is the endpoint's world, so pricing against it
    // rather than against `residual` is the same question the runner asks.

    // Price the model. Unresolvable = nothing honest to refuse on (the
    // engine's own load gate still guards the actual load).
    let Some((path, weights, kind, workspace)) =
        crate::estimate::resolve_weights_for(state, req.model, req.artifact)
    else {
        return Ok(Admitted::default());
    };

    // The grant, estimator-priced when the file is on disk to probe. The
    // envelope is what this endpoint will actually serve (its own max_ctx /
    // max_batch, runner defaults when unset): budgets pay for the config
    // asked for, not the model's theoretical maximum - that's what leaves
    // the remainder of the card startable for the next model.
    if let Some(report) = state.probes.get(&path) {
        use paddock_estimator::{Device, Envelope, Fit, KvDtype, ModelShape, estimate};
        let mut shape = ModelShape::from_report(&report, weights, kind);
        // Match the resolved file, not an implicit default quant. The same
        // backend layout contract prices both the catalog and actual admission.
        let runtime = state
            .registry
            .catalog()
            .models
            .iter()
            .flat_map(|m| m.weights())
            .find(|a| {
                a.files
                    .first()
                    .is_some_and(|f| state.registry.models_dir().join(&f.dest) == path)
            })
            .map(|a| &a.runtime);
        if let Some(memory) = runtime.and_then(|r| r.memory.as_ref()) {
            memory.apply(&mut shape);
        }
        // Declared serving scratch (MoE staging) is pinned at load, so the
        // grant has to cover it just like the tower below.
        shape.workspace_bytes = workspace;
        let ctx_cap = req.max_ctx.unwrap_or(RUNNER_DEFAULT_MAX_CTX) as u64;
        shape.max_ctx = if shape.max_ctx == 0 {
            ctx_cap
        } else {
            shape.max_ctx.min(ctx_cap)
        };
        // A vision endpoint holds its mmproj resident from load, so the budget
        // has to cover it or the grant is short by the tower's whole file size
        // on every vision start. Only when vision is actually on: the
        // supervisor drops the mmproj on `spec.vision == Some(false)`, and
        // charging it anyway refused starts that would have fit.
        //
        // An image lane's text encoder and VAE ride the same term with no
        // switch at all - resident from load, for the endpoint's life - and
        // are priced for the DiT actually resolved, since the compact DiT
        // pairs with the compact encoder. The first image start was granted
        // 15.6 GB against 16.85 GB of weights alone because this was missing.
        let row = state
            .registry
            .catalog()
            .models
            .iter()
            .find(|m| m.id == req.model);
        let lane = row.map_or(0, |m| {
            let weights_artifact = m.weights().find(|a| {
                a.files
                    .first()
                    .is_some_and(|f| state.registry.models_dir().join(&f.dest) == path)
            });
            crate::estimate::lane_companion_bytes_for(m, &state.registry, weights_artifact)
        });
        shape.tower_bytes = lane
            + row.map_or(0, |m| {
                crate::estimate::towers_bytes_for(m, &state.registry, None, req.vision, req.audio)
            });
        // A speculating endpoint holds its drafter resident for its whole life,
        // so it comes out of the same budget as the weights. In-file MTP adds
        // no drafter bytes (already inside `weights`) but still widens the
        // verify plane, which SpecCost's default carries.
        let drafter_bytes = state
            .registry
            .catalog()
            .models
            .iter()
            .find(|m| m.id == req.model)
            .and_then(|m| {
                m.artifacts
                    .iter()
                    .find(|a| a.kind == crate::registry::ArtifactKind::Drafter)
            })
            .map_or(0, |a| a.total_size());
        let mut env = Envelope {
            concurrency: req.max_batch.unwrap_or(RUNNER_DEFAULT_MAX_BATCH).max(1) as u64,
            // The width the RUNNER will serve. A card with no FP8 tensor
            // cores has its fp8 request downgraded to f16 at load
            // (serving.rs::apply_kv_dtype), which DOUBLES the KV pool - so
            // admitting on the fp8 rate grants a budget the runner then
            // exceeds, which is exactly what this guard exists to prevent.
            // a row whose default is NVFP4 (Qwen4's trained class) prices
            // that, unless the form asked for an fp8 / f16 cache explicitly
            kv_dtype: if req.fp8_kv.is_none()
                && row.and_then(|m| m.kv_default.as_deref()) == Some("nvfp4")
            {
                KvDtype::Nvfp4
            } else if req.fp8_kv.unwrap_or_else(|| {
                row.and_then(|m| m.kv_default.as_deref())
                    .is_some_and(|k| matches!(k, "fp8_e4m3" | "fp8"))
            }) && state
                .readiness
                .cc
                .is_none_or(|cc| paddock_models::gpu_support::fp8_kv((cc[0], cc[1])))
            {
                KvDtype::Fp8E4m3
            } else {
                KvDtype::F16
            },
            spec: req.spec.then(|| paddock_estimator::SpecCost {
                drafter_bytes,
                ..Default::default()
            }),
            offload: req
                .offload_ram_bytes
                .map(paddock_estimator::OffloadCost::armed),
        };
        if let Some(runtime) = runtime {
            env.kv_dtype = runtime.estimate_kv_dtype(env.kv_dtype);
        }
        // A fixed budget is the endpoint's whole world - price inside it, not
        // inside the card's residual (see bar 2 above).
        let ceiling = req.fixed_need.unwrap_or(residual);
        let device = Device {
            free_bytes: ceiling,
            total_bytes: total,
        };
        // A defaulted window is the catalog's target: fit it to this card at
        // this concurrency before pricing it (fit_window).
        let mut fitted = None;
        let est = if req.fit_ctx && shape.kind == paddock_estimator::ModelKind::Generative {
            let (ctx, est) = fit_window(shape.max_ctx, |ctx| {
                let mut at = shape.clone();
                at.max_ctx = ctx;
                estimate(&at, &env, &device)
            });
            if req.max_ctx != Some(ctx as usize) {
                tracing::info!(model = %req.model, target = ?req.max_ctx, fitted = ctx, "default window fitted to the card");
                fitted = Some(ctx as usize);
            }
            shape.max_ctx = ctx;
            est
        } else {
            estimate(&shape, &env, &device)
        };
        if let Fit::DoesNotFit { short_by_bytes } = est.fit {
            if let Some(budget) = req.fixed_need {
                tracing::warn!(model = %req.model, resident = est.resident, budget, "VRAM admission refused a start (configured budget too small for the envelope)");
                return Err(AdmissionRefusal {
                    message: format!(
                        "won't start: this endpoint's configured vram_budget is {:.1} GiB, but serving {} at max_ctx {} x max_batch {} needs at least {:.1} GiB (short {:.1} GiB). Raise vram_budget, or lower max_ctx / max_batch in the config file.",
                        gib(budget),
                        req.model,
                        req.max_ctx.unwrap_or(RUNNER_DEFAULT_MAX_CTX),
                        req.max_batch.unwrap_or(RUNNER_DEFAULT_MAX_BATCH),
                        gib(est.resident),
                        gib(short_by_bytes),
                    ),
                    // Nothing to evict: the ceiling is this file's own number,
                    // not the fleet's claim on the card.
                    eviction: None,
                });
            }
            tracing::warn!(model = %req.model, resident = est.resident, residual, total, "VRAM admission refused a spawn");
            return Err(AdmissionRefusal {
                message: format!(
                    "won't fit: this model needs at least {:.1} GiB resident but only {:.1} GiB of the card's {:.1} GiB is unclaimed (short {:.1} GiB) - {}. Stop a model first, or pick a smaller quant. (Loading anyway would page VRAM into system RAM and freeze the machine.)",
                    gib(est.resident),
                    gib(residual),
                    gib(total),
                    gib(short_by_bytes),
                    others,
                ),
                eviction: Some(eviction_offer(cands, residual, est.resident)),
            });
        }
        // resident must fit; the KV pool takes what this envelope can use of
        // the rest - grant exactly that, never the whole residual. Floor at
        // weights + 1.5 GiB: the engine's own load gate wants weights + 1 GiB
        // inside the budget, and an ENCODER's resident (weights + context, no
        // decode pools) sits under that while its transient activations still
        // need real headroom.
        // A verbatim start priced clean: keep the file's own number, never
        // rewrite it from under the operator.
        if req.fixed_need.is_some() {
            return Ok(Admitted {
                max_ctx: fitted,
                ..Default::default()
            });
        }
        let grant_mib = (est.resident + est.kv_pool)
            .max(weights + (3 << 29))
            .min(residual)
            .div_ceil(1 << 20);
        tracing::info!(
            model = %req.model,
            grant_mib,
            resident = est.resident,
            kv_pool = est.kv_pool,
            residual,
            max_ctx = shape.max_ctx,
            "VRAM admission granted a budget"
        );
        return Ok(Admitted {
            grant: Some(grant_mib),
            max_ctx: fitted,
            gpu: None,
        });
    }

    // No probeable file yet (pre-download spawn, foreign path): the plain
    // arithmetic - exact weights + the vision tower's file size + a
    // conservative floor - admits or refuses, and no budget is written (the
    // runner sizes free-at-load; committed accounting falls back to its live
    // ledger). The companion bytes - the mmproj, an image lane's text
    // encoder and VAE - are known from the catalog even here: the file does
    // not have to exist for its size to be a fact.
    let mmproj = state
        .registry
        .catalog()
        .models
        .iter()
        .find(|m| m.id == req.model)
        .map_or(0, |m| {
            // the floor charges the picture tower whatever the switch (as
            // it always did); a split model's audio tower by its own
            crate::estimate::towers_bytes_for(m, &state.registry, None, true, req.audio)
                + crate::estimate::lane_companion_bytes_for(m, &state.registry, None)
        });
    // Unprobeable + a configured budget: bar 1 already cleared it against the
    // fleet, and there is no shape to price bar 2 with. The engine's own load
    // gate is the remaining guard, as it was before budgets.
    if req.fixed_need.is_some() {
        return Ok(Admitted::default());
    }
    // the declared serving workspace is pinned at load like the companions
    let need = weights + mmproj + workspace + ADMIT_FLOOR;
    if need > residual {
        tracing::warn!(model = %req.model, need, residual, total, "VRAM admission refused a spawn");
        return Err(AdmissionRefusal {
            message: format!(
                "won't fit: this model needs at least {:.1} GiB but only {:.1} GiB of the card's {:.1} GiB is unclaimed - {}. Stop a model first, or pick a smaller quant. (Loading anyway would page VRAM into system RAM and freeze the machine.)",
                gib(need),
                gib(residual),
                gib(total),
                others,
            ),
            eviction: Some(eviction_offer(cands, residual, need)),
        });
    }
    Ok(Admitted::default())
}

/// The row this start serves, when it is one that takes several cards.
fn split_artifact<'a>(
    state: &'a Arc<AppState>,
    req: &AdmitReq<'_>,
) -> Option<(
    &'a crate::registry::CatalogModel,
    &'a crate::registry::CatalogArtifact,
)> {
    let identified = state
        .registry
        .identify_weights(std::path::Path::new(req.model));
    let model = state.registry.catalog_of(req.model).or_else(|| {
        let (model, _) = identified.as_ref()?;
        state.registry.catalog_of(model)
    })?;
    let artifact = req
        .artifact
        .or_else(|| identified.as_ref().map(|(_, a)| a.as_str()))
        .and_then(|a| model.artifact(a))
        .or_else(|| {
            let mut all = model.weights();
            all.find(|a| state.registry.is_artifact_installed(a))
        })
        .or_else(|| model.default_weights())?;
    (artifact.runtime.cards() > 1).then_some((model, artifact))
}

/// Bytes on a card held by programs that are not ours. 0 where the driver
/// hides them (WDDM): the runner's own load gate reads the card itself.
fn foreign(card: &crate::telemetry::GpuInfo, views: &[crate::supervisor::RunnerView]) -> u64 {
    let of = card.procs.iter();
    of.filter(|p| !views.iter().any(|v| v.pid == p.pid))
        .filter_map(|p| p.mem)
        .sum()
}

/// Admission for a model dealt over several cards. Every card holds the same
/// share, so the one with the least room is the one that is priced, and the
/// grant is a card's. A start that names no cards gets the ones with the most
/// room, other programs' memory counted: nobody looked at them.
async fn split_admission(
    state: &Arc<AppState>,
    req: AdmitReq<'_>,
    snap: &crate::telemetry::GpuSnapshot,
    model: &crate::registry::CatalogModel,
    artifact: &crate::registry::CatalogArtifact,
) -> Result<Admitted, AdmissionRefusal> {
    use paddock_estimator::{Device, Envelope, Fit, KvDtype};
    let refuse = |message: String| {
        tracing::warn!(model = %req.model, "{message}");
        AdmissionRefusal {
            message,
            eviction: None,
        }
    };
    let (need, have) = (artifact.runtime.cards(), snap.gpus.len());
    if have < need {
        return Err(refuse(format!(
            "won't start: {} runs on {need} graphics cards together and this machine has {have}.",
            model.display
        )));
    }
    let named = req.gpu_pin.map(|p| crate::cards::named(p, snap));
    if let Some(named) = &named
        && (named.len() != need || (1..need).any(|i| named[..i].contains(&named[i])))
    {
        return Err(refuse(format!(
            "won't start: {} runs on {need} graphics cards together. Choose {need} different ones, or none to let Paddock choose.",
            model.display
        )));
    }

    let views = state.supervisor.list().await;
    let mut cards = Vec::new();
    for g in &snap.gpus {
        if named.as_ref().is_some_and(|n| !n.contains(&g.index)) {
            continue;
        }
        let Some(total) = g.mem_total else { continue };
        let claims = Claims::on(state, snap, &views, g.index, req.freeing_port).await;
        let residual = claims.residual(total).saturating_sub(foreign(g, &views));
        cards.push((g.index, total, residual, claims));
    }
    let room = |card: u32| cards.iter().find(|c| c.0 == card).map_or(0, |c| c.2);
    let Some(chosen) = named
        .clone()
        .or_else(|| crate::cards::elect(snap, need, room))
    else {
        return Ok(Admitted::default());
    };
    if req.verbatim && named.is_none() {
        let list: Vec<String> = chosen.iter().map(u32::to_string).collect();
        return Err(refuse(format!(
            "won't start: {} runs on {need} graphics cards together and its config file names none. Add gpu = \"{}\" to it ({} have the most room).",
            model.display,
            list.join(","),
            crate::cards::spoken(&chosen),
        )));
    }
    let gpu = named.is_none().then(|| {
        let list: Vec<String> = chosen.iter().map(u32::to_string).collect();
        tracing::info!(model = %req.model, cards = ?chosen, "cards chosen for a split model");
        list.join(",")
    });
    let admitted = |grant, max_ctx| Admitted {
        grant,
        max_ctx,
        gpu: gpu.clone(),
    };
    cards.retain(|c| chosen.contains(&c.0));
    let Some((tight, total, residual, claims)) = cards.into_iter().min_by_key(|c| c.2) else {
        return Ok(admitted(None, None)); // no memory reading to price against
    };
    let (on, others) = (crate::cards::spoken(&chosen), claims.spoken(&views));
    if let Some(budget) = req.fixed_need
        && budget > residual
    {
        return Err(AdmissionRefusal {
            message: format!(
                "won't fit: this endpoint's configured vram_budget is {:.1} GiB on each of {on}, but only {:.1} GiB of GPU {tight}'s {:.1} GiB is unclaimed - {others}. Stop a model first, or lower vram_budget in the config file.",
                gib(budget),
                gib(residual),
                gib(total),
            ),
            eviction: Some(eviction_offer(claims.cands, residual, budget)),
        });
    }

    let Some(mut shape) =
        crate::estimate::artifact_shape(state, model, artifact, req.vision, req.audio)
    else {
        return Ok(admitted(None, None));
    };
    let env = Envelope {
        concurrency: req.max_batch.unwrap_or(RUNNER_DEFAULT_MAX_BATCH).max(1) as u64,
        kv_dtype: artifact.runtime.estimate_kv_dtype(
            if req
                .fp8_kv
                .unwrap_or(model.kv_default.as_deref() == Some("fp8_e4m3"))
            {
                KvDtype::Fp8E4m3
            } else {
                KvDtype::F16
            },
        ),
        spec: crate::estimate::artifact_spec(model, artifact, req.spec),
        offload: req
            .offload_ram_bytes
            .map(paddock_estimator::OffloadCost::armed),
    };
    let asked = req.max_ctx.unwrap_or(RUNNER_DEFAULT_MAX_CTX) as u64;
    shape.max_ctx = shape.max_ctx.min(asked);
    let ceiling = req.fixed_need.unwrap_or(residual);
    let device = Device {
        free_bytes: ceiling,
        total_bytes: total,
    };
    let price = |ctx: u64| {
        let mut at = shape.clone();
        at.max_ctx = ctx;
        paddock_estimator::estimate(&at, &env, &device)
    };
    let (ctx, est) = if req.fit_ctx {
        fit_window(shape.max_ctx, price)
    } else {
        (shape.max_ctx, price(shape.max_ctx))
    };
    let fitted = (req.fit_ctx && req.max_ctx != Some(ctx as usize)).then_some(ctx as usize);
    if let Fit::DoesNotFit { short_by_bytes } = est.fit {
        tracing::warn!(model = %req.model, resident = est.resident, ceiling, total, "VRAM admission refused a split start");
        return Err(AdmissionRefusal {
            message: format!(
                "won't fit: {} needs at least {:.1} GiB on each of {on} at {ctx} tokens x {} at once, and GPU {tight} has {:.1} GiB of its {:.1} GiB to give (short {:.1} GiB) - {others}. {}",
                model.display,
                gib(est.resident),
                env.concurrency,
                gib(ceiling),
                gib(total),
                gib(short_by_bytes),
                if req.fixed_need.is_some() {
                    "Raise vram_budget, or lower max_ctx / max_batch in the config file."
                } else {
                    "Stop a model first, or choose other cards."
                },
            ),
            // a budget is the file's own number, not the fleet's claim
            eviction: req
                .fixed_need
                .is_none()
                .then(|| eviction_offer(claims.cands, residual, est.resident)),
        });
    }
    if req.fixed_need.is_some() {
        return Ok(admitted(None, fitted));
    }
    let grant_mib = (est.resident + est.kv_pool)
        .max(shape.weight_bytes + (3 << 29))
        .min(residual)
        .div_ceil(1 << 20);
    tracing::info!(
        model = %req.model,
        grant_mib,
        cards = ?chosen,
        resident = est.resident,
        kv_pool = est.kv_pool,
        residual,
        max_ctx = ctx,
        "VRAM admission granted a budget on each card"
    );
    Ok(admitted(Some(grant_mib), fitted))
}

pub(super) fn pin_budget_text(text: &str, grant: u64) -> String {
    crate::automatic_budget::pin(text, grant)
}

pub(super) async fn metal_admission(
    state: &Arc<AppState>,
    req: AdmitReq<'_>,
) -> Result<Admitted, AdmissionRefusal> {
    use paddock_estimator::{Device, Envelope, KvDtype};
    let refuse = |message| AdmissionRefusal {
        message,
        eviction: None,
    };
    let (snapshot, free) = crate::metal_memory::available(state, req.freeing_port)
        .await
        .ok_or_else(|| {
            refuse("Cannot read Apple unified-memory availability; no model was started.".into())
        })?;
    let host = req.offload_ram_bytes.unwrap_or(0);
    let free = free.saturating_sub(host);
    if req.fixed_need.is_some_and(|need| need > free) {
        return Err(refuse(format!(
            "The configured memory budget exceeds the {:.1} GiB available after other models and RAM caches. Lower the budget or stop another instance.",
            free as f64 / (1u64 << 30) as f64
        )));
    }
    let identified = state
        .registry
        .identify_weights(std::path::Path::new(req.model));
    let model = state.registry.catalog_of(req.model).or_else(|| {
        identified
            .as_ref()
            .and_then(|(m, _)| state.registry.catalog_of(m))
    });
    let artifact = model.and_then(|m| {
        req.artifact
            .or_else(|| identified.as_ref().map(|(_, a)| a.as_str()))
            .and_then(|a| m.artifact(a))
            .or_else(|| m.default_weights_for_backend("metal", None))
    });
    let (mut shape, env) = if let (Some(model), Some(artifact)) = (model, artifact) {
        let shape = crate::estimate::artifact_shape(state, model, artifact, req.vision, req.audio);
        (
            shape,
            Envelope {
                concurrency: req.max_batch.unwrap_or(1).max(1) as u64,
                kv_dtype: artifact.runtime.estimate_kv_dtype(KvDtype::F16),
                spec: crate::estimate::artifact_spec(model, artifact, req.spec),
                offload: req
                    .offload_ram_bytes
                    .map(paddock_estimator::OffloadCost::armed),
            },
        )
    } else {
        (
            None,
            Envelope {
                concurrency: req.max_batch.unwrap_or(1).max(1) as u64,
                kv_dtype: KvDtype::F16,
                spec: None,
                offload: None,
            },
        )
    };
    let ceiling = req.fixed_need.unwrap_or(free);
    let mut fitted = None;
    let required = if let Some(shape) = &mut shape {
        shape.max_ctx = shape.max_ctx.min(req.max_ctx.unwrap_or(32768) as u64);
        let device = Device {
            free_bytes: ceiling,
            total_bytes: snapshot.limit,
        };
        // The cache geometry follows the window, so every try re-derives it.
        let at = |ctx: u64| {
            let mut s = shape.clone();
            s.max_ctx = ctx;
            if let Some(model) = model {
                crate::estimate::metal_cache_shape(&mut s, model, artifact, &env);
            }
            s
        };
        // Same fit as CUDA admission: a defaulted window is a target.
        let ctx = if req.fit_ctx && shape.kind == paddock_estimator::ModelKind::Generative {
            let ctx = fit_window(shape.max_ctx, |ctx| {
                crate::estimate::backend_estimate("metal", &at(ctx), &env, &device)
            })
            .0;
            if req.max_ctx != Some(ctx as usize) {
                fitted = Some(ctx as usize);
            }
            ctx
        } else {
            shape.max_ctx
        };
        let priced = at(ctx);
        *shape = priced;
        let estimate = crate::estimate::backend_estimate("metal", shape, &env, &device);
        if matches!(estimate.fit, paddock_estimator::Fit::DoesNotFit { .. })
            || (shape.kind == paddock_estimator::ModelKind::Generative
                && estimate.max_ctx < shape.max_ctx)
        {
            return Err(refuse(format!(
                "This model does not fit the available unified-memory budget at {} tokens and {} concurrent requests. Lower context/concurrency or stop another instance.",
                shape.max_ctx, env.concurrency
            )));
        }
        (estimate.resident + estimate.kv_pool).max(shape.weight_bytes + (1 << 30))
    } else {
        // Unknown/imported layouts get a real hard ceiling, never an unbounded
        // load. The runner validates the layout inside that reserved budget.
        let weights = artifact
            .map(|a| a.total_size())
            .or_else(|| crate::estimate::resolve_weight_bytes_for(state, req.model, req.artifact))
            .ok_or_else(|| {
                refuse(
                    "Cannot determine checkpoint weight size. Select an installed checkpoint path or a catalog export."
                        .into(),
                )
            })?;
        if weights.saturating_add(3 << 30) > ceiling {
            return Err(refuse(
                "The checkpoint weights and runtime allowance exceed available unified memory."
                    .into(),
            ));
        }
        ceiling
    };
    if required > ceiling || ceiling < 1 << 20 {
        return Err(refuse("Insufficient unified memory for this model.".into()));
    }
    Ok(Admitted {
        grant: req
            .fixed_need
            .is_none()
            .then_some(required.div_ceil(1 << 20).min(free >> 20)),
        max_ctx: fitted,
        gpu: None,
    })
}

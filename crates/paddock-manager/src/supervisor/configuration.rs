//! One config parser/projection shared by web, native and runner supervision.
use super::*;

/// Lay a freshly rendered config over the file as it stands: owned keys come
/// from `rendered` (absent there = removed), everything else survives from
/// `current`, comments and layout included.
///
/// Why not just hand back `rendered`: the Studio's Simple tab renders through
/// this so its settings can appear in the Advanced/file tabs, and a file may
/// hold keys Simple has no control for. Replacing the text wholesale would fix
/// one silent loss by introducing another. The saves of that tab write through
/// it for the same reason (`laid_over`).
///
/// `toml_edit` keeps the user's comments and key order, but inserting a new
/// scalar into a document that already ends in an array-of-tables would place it
/// after that block, where TOML reads it as a member of the last table. Rather
/// than reason about item positions, the merge VERIFIES itself: if the edited
/// text does not parse back to the value the merge intended, it falls back to a
/// plain re-serialization, which loses comments but can never lose meaning. The
/// common case - every owned key already present, because the manager wrote the
/// file - is an in-place value swap that never trips the fallback.
pub fn merge_owned_keys(current: &str, rendered: &str) -> Result<String, String> {
    use toml::Value;
    let cur_val: Value =
        toml::from_str(current).map_err(|e| format!("current config is not valid TOML: {e}"))?;
    let new_val: Value =
        toml::from_str(rendered).map_err(|e| format!("rendered config is not valid TOML: {e}"))?;
    let (Some(cur_tbl), Some(new_tbl)) = (cur_val.as_table(), new_val.as_table()) else {
        return Err("a config file must be a TOML table".into());
    };
    // what the merge means, as a value - the yardstick for the check below
    let mut want = cur_tbl.clone();
    for k in OWNED_CONFIG_KEYS {
        match new_tbl.get(*k) {
            Some(v) => {
                want.insert((*k).to_string(), v.clone());
            }
            None => {
                want.remove(*k);
            }
        }
    }
    // `no_spec` is the older spelling of spec = "off", and the runner refuses a
    // file where the two disagree: a rendered policy takes its place.
    let respelled = new_tbl.contains_key("spec");
    if respelled {
        want.remove("no_spec");
    }
    // A key the renderer emits but nobody declared: keep it (dropping it would
    // silently un-set a real setting) and let the test say so on the next build.
    for (k, v) in new_tbl {
        if !OWNED_CONFIG_KEYS.contains(&k.as_str()) {
            tracing::warn!(key = %k, "rendered config key is not in OWNED_CONFIG_KEYS - add it there");
            want.insert(k.clone(), v.clone());
        }
    }
    let mut doc: toml_edit::DocumentMut = current
        .parse()
        .map_err(|e| format!("current config is not valid TOML: {e}"))?;
    let new_doc: toml_edit::DocumentMut = rendered
        .parse()
        .map_err(|e| format!("rendered config is not valid TOML: {e}"))?;
    for k in OWNED_CONFIG_KEYS {
        match new_doc.get(k) {
            Some(item) => doc[*k] = item.clone(),
            None => {
                doc.remove(k);
            }
        }
    }
    if respelled {
        doc.remove("no_spec");
    }
    for (k, _) in new_tbl {
        if !OWNED_CONFIG_KEYS.contains(&k.as_str())
            && let Some(item) = new_doc.get(k)
        {
            doc[k.as_str()] = item.clone();
        }
    }
    let merged = doc.to_string();
    match toml::from_str::<Value>(&merged) {
        Ok(Value::Table(t)) if t == want => Ok(merged),
        _ => {
            tracing::debug!(
                "merged config did not round-trip - re-serializing without the original comments"
            );
            let body = toml::to_string_pretty(&Value::Table(want))
                .map_err(|e| format!("could not serialize the merged config: {e}"))?;
            Ok(crate::automatic_budget::preserve(
                rendered,
                format!("{CONFIG_HEADER}{body}"),
            ))
        }
    }
}

impl Supervisor {
    /// Reconstruct a SpawnSpec from an endpoint's config FILE alone - the file
    /// is the truth for everything the endpoint serves with, catalog identity
    /// included: `[catalog]` names the model, `model` names the
    /// bytes, and `Registry::identity_for` reconciles the two. A file without
    /// the block falls back to its weights path (a filesystem path is a valid
    /// spawn model) and an election can still layer identity on top, which is
    /// what every config written before the `[catalog]` block existed does.
    pub fn spec_from_config_file(&self, path: &Path) -> Result<SpawnSpec, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|err| format!("config file {} unreadable: {err}", path.display()))?;
        self.spec_from_config_text(&raw)
            .map_err(|err| format!("config file {}: {err}", path.display()))
    }

    /// The same projection, over config TEXT that need not be on disk yet.
    ///
    /// This is what `/api/servers/project` serves, and it exists so the Studio's
    /// Simple tab has no rule of its own. The editor works on an unsaved buffer,
    /// so it cannot read the saved file - and the previous answer, re-deriving
    /// the model identity in the browser, is what produced two separate
    /// disagreements in one day (`/api/servers` vs `heal_spec_identity`, then
    /// the browser vs `identify_weights`). A mirror kept in sync by hand is a
    /// defect with a delay fuse; one implementation, reachable over HTTP, has no
    /// second copy to drift.
    pub fn spec_from_config_text(&self, raw: &str) -> Result<SpawnSpec, String> {
        // A leading BOM is tolerated by Rust's toml and refused by the Studio's
        // parser, which cost a session. Strip it here so the one parser
        // both halves now share cannot disagree about it either.
        let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
        let v: toml::Value =
            toml::from_str(raw).map_err(|err| format!("does not parse as TOML: {err}"))?;
        crate::native_endpoints::validate_residency(&v)?;
        let get_usize = |k: &str| {
            v.get(k)
                .and_then(toml::Value::as_integer)
                .map(|n| n as usize)
        };
        let get_str = |k: &str| v.get(k).and_then(toml::Value::as_str).map(String::from);
        let mcp_servers = v
            .get("mcp_servers")
            .and_then(|x| serde_json::to_value(x).ok())
            .and_then(|x| match x {
                serde_json::Value::Array(a) => Some(a),
                _ => None,
            })
            .unwrap_or_default();
        // The `[forensics]` block round-trips as a whole: enabled + any hand-set
        // auto/tool/device. A block that does not deserialize (a stray key) is
        // simply dropped from the projection rather than failing the whole
        // parse - the same forgiving stance the rest of this reader takes.
        let forensics = v
            .get("forensics")
            .cloned()
            .and_then(|x| x.try_into::<ForensicsSpec>().ok());
        let kv_offload = v
            .get("kv_offload")
            .cloned()
            .and_then(|x| x.try_into::<KvOffloadSpec>().ok());
        // Catalog identity: what the file DECLARES, reconciled against the
        // weights it points at. `identity_for` handles a file with no block -
        // which is every config written before that block existed - by recognizing the
        // weights, so nothing on disk needs migrating.
        let weights = get_str("model").unwrap_or_default();
        let declared = v.get("catalog").and_then(toml::Value::as_table);
        let ident = self.registry.identity_for(
            declared.and_then(|c| {
                Some((
                    c.get("model").and_then(toml::Value::as_str)?,
                    c.get("artifact").and_then(toml::Value::as_str),
                ))
            }),
            Path::new(&weights),
        );
        Ok(SpawnSpec {
            residency: v
                .get("residency")
                .cloned()
                .map(|v| v.try_into())
                .transpose()
                .map_err(|_| "Invalid model residency policy.")?,
            kv_offload,
            // identity when we have one, the weights path otherwise - a
            // filesystem path is a valid spawn model
            model: ident.as_ref().map_or(weights, |(id, _)| id.clone()),
            artifact: ident.and_then(|(_, a)| a),
            drafter: declared
                .and_then(|c| c.get("drafter"))
                .and_then(toml::Value::as_str)
                .map(str::to_owned),
            // a start re-serves what is on disk; never re-downloads a
            // deleted model behind the operator's back
            pull: false,
            fp8_native: get_str("fp8_native").is_some(),
            // the config file speaks for itself: a file with mmproj serves
            // vision. Preserve both explicit answers for optional bundled
            // towers, which have no mmproj key to carry an enabled state.
            vision: v.get("vision").and_then(toml::Value::as_bool),
            // the audio tower is opt-in, so both answers are kept: a file
            // with `audio_mmproj` serves audio, one with `audio = false`
            // does not, and a re-render must not fall back to the default
            audio: if v.get("audio_mmproj").is_some() {
                Some(true)
            } else {
                v.get("audio").and_then(toml::Value::as_bool)
            },
            host: get_str("host")
                .map(|host| host.parse().map_err(|_| "invalid endpoint bind address"))
                .transpose()?,
            port: v
                .get("port")
                .and_then(toml::Value::as_integer)
                .map(|n| n as u16),
            max_ctx: get_usize("max_ctx"),
            max_batch: get_usize("max_batch"),
            api_key: get_str("api_key"),
            runner_version: None,
            gpu: get_str("gpu"),
            persist: true,
            pinned: false,
            web_search_provider: get_str("web_search_provider"),
            web_search_api_key: get_str("web_search_api_key"),
            mcp_servers,
            kv_cache_dtype: get_str("kv_cache_dtype"),
            // `no_spec` is the older spelling of spec = "off"
            spec_policy: get_str("spec").or_else(|| {
                (v.get("no_spec").and_then(toml::Value::as_bool) == Some(true))
                    .then(|| "off".to_owned())
            }),
            vram_budget: v
                .get("vram_budget")
                .and_then(toml::Value::as_integer)
                .filter(|_| !crate::automatic_budget::is_automatic(raw))
                .map(|n| n.max(0) as u64),
            automatic_budget: None,
            evict: Vec::new(),
            forensics,
        })
    }

    /// The Start/Edit page's Simple tab, projected from config TEXT.
    ///
    /// Everything here is READ from the buffer; nothing is invented and nothing
    /// is written. It exists so the browser holds no reconciliation rule of its
    /// own - see `spec_from_config_text` for what that cost when it did.
    pub fn project_config_text(&self, raw: &str) -> Result<ConfigProjection, String> {
        let spec = self.spec_from_config_text(raw)?;
        // `mmproj` presence is the optional vision switch, and SpawnSpec deliberately
        // carries `vision: None` for a file ("the file speaks for itself" - a
        // spawn must not re-decide it), so read it here rather than bend that.
        let trimmed = raw.strip_prefix('\u{feff}').unwrap_or(raw);
        let v: toml::Value = toml::from_str(trimmed).map_err(|e| e.to_string())?;
        let runtime = self
            .registry
            .catalog_of(&spec.model)
            .and_then(|m| spec.artifact.as_deref().and_then(|id| m.artifact(id)))
            .map(|a| &a.runtime);
        let towers = runtime.and_then(|r| r.optional_towers.as_ref());
        let embedded_vision = runtime.is_some_and(|r| r.embedded_vision)
            || towers.and_then(|t| t.vision.as_ref()).is_some_and(|t| {
                v.get("vision")
                    .and_then(toml::Value::as_bool)
                    .unwrap_or(t.default)
            });
        let bundled_audio = towers.and_then(|t| t.audio.as_ref()).is_some_and(|t| {
            v.get("audio")
                .and_then(toml::Value::as_bool)
                .unwrap_or(t.default)
        });
        Ok(ConfigProjection {
            residency: spec.residency,
            residency_supported: crate::native_endpoints::residency_supported(&v),
            weights: v
                .get("model")
                .and_then(toml::Value::as_str)
                .map(String::from),
            vision: (v.get("mmproj").is_some() || embedded_vision)
                && v.get("vision").and_then(toml::Value::as_bool) != Some(false),
            audio: (v.get("audio_mmproj").is_some() || bundled_audio)
                && v.get("audio").and_then(toml::Value::as_bool) != Some(false),
            fp8_native: spec.fp8_native,
            model: spec.model,
            artifact: spec.artifact,
            drafter: spec.drafter,
            max_ctx: spec.max_ctx,
            max_batch: spec.max_batch,
            gpu: spec.gpu,
            kv_cache_dtype: spec.kv_cache_dtype,
            spec: spec.spec_policy,
            api_key: spec.api_key,
            vram_budget: spec.vram_budget,
            web_search_provider: spec.web_search_provider,
            web_search_api_key: spec.web_search_api_key,
            mcp_servers: spec.mcp_servers,
            forensics: spec.forensics,
            kv_offload: spec.kv_offload,
        })
    }
}

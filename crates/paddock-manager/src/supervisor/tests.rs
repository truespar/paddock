use super::*;

/// Exercise the installed-model resolver, not preview's missing-download
/// fallback. These tiny files satisfy catalog presence checks only; no
/// weights are downloaded or loaded by these control-plane tests.
fn installed_model_supervisor(
    dir: &Path,
    model_id: &str,
    default_spec: Option<&str>,
) -> Supervisor {
    installed_model_supervisor_on(dir, model_id, default_spec, "metal")
}

/// The same on a chosen backend - a CUDA-only row has no Metal artifacts.
fn installed_model_supervisor_on(
    dir: &Path,
    model_id: &str,
    default_spec: Option<&str>,
    backend: &str,
) -> Supervisor {
    let source = crate::registry::Registry::new(dir.join("models")).with_backend(backend);
    let mut model = source.catalog_of(model_id).unwrap().clone();
    for artifact in &mut model.artifacts {
        if let Some(policy) = default_spec {
            artifact.runtime.default_spec = Some(policy.into());
        }
    }
    installed_catalog_supervisor(dir, model, backend)
}

fn installed_catalog_supervisor(
    dir: &Path,
    mut model: crate::registry::CatalogModel,
    backend: &str,
) -> Supervisor {
    let models = dir.join("models");
    for artifact in &mut model.artifacts {
        for file in &mut artifact.files {
            file.size = 1;
            let path = models.join(&file.dest);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"x").unwrap();
        }
    }
    let registry = crate::registry::Registry::from_catalog(
        crate::registry::Catalog {
            schema: 3,
            models: vec![model],
        },
        models.clone(),
    )
    .with_backend(backend);
    Supervisor::new(
        SpawnDefaults {
            runner_bin: None,
            runners_dir: dir.join("runners"),
            device: backend.into(),
            kernel_pack: None,
            models_dirs: vec![models],
            logs_dir: dir.join("logs"),
            work_dir: dir.into(),
            base_port: 18100,
            health_timeout: Duration::from_secs(1),
        },
        Arc::new(registry),
        None,
        None,
    )
}

#[tokio::test]
async fn automatic_memory_is_reserved_but_not_projected_as_a_user_limit() {
    let dir = tempfile::tempdir().unwrap();
    let sup = installed_model_supervisor(dir.path(), "embeddinggemma-2", None);
    let spec = SpawnSpec {
        model: "embeddinggemma-2".into(),
        artifact: Some("mlx8".into()),
        vram_budget: Some(2048),
        automatic_budget: Some(2048),
        ..Default::default()
    };
    let config = sup.preview_config(spec).await.unwrap();
    assert!(crate::automatic_budget::is_automatic(&config));
    sup.write_config_file_deferred(18100, &config, None)
        .unwrap();
    assert_eq!(sup.config_vram_budget(18100), Some(2048));
    assert_eq!(sup.project_config_text(&config).unwrap().vram_budget, None);
    let native = crate::native_endpoints::projection(&sup, 18100).unwrap();
    assert!(native["settings"]["vram_budget"].is_null());
    // Editing the number invalidates the marker; explicit limits survive.
    let explicit = config.replace("vram_budget = 2048", "vram_budget = 3072");
    sup.write_config_file_deferred(18100, &explicit, None)
        .unwrap();
    assert_eq!(
        sup.project_config_text(&explicit).unwrap().vram_budget,
        Some(3072)
    );
    let native = crate::native_endpoints::projection(&sup, 18100).unwrap();
    assert_eq!(native["settings"]["vram_budget"], 3072);
}

#[tokio::test]
async fn optional_bundled_towers_round_trip_without_foreign_companions() {
    let dir = tempfile::tempdir().unwrap();
    let registry = crate::registry::Registry::new(dir.path().join("models")).with_backend("metal");
    let mut model = registry.catalog_of("embeddinggemma-2").unwrap().clone();
    let weights = model.artifacts.iter_mut().find(|a| a.id == "q8").unwrap();
    weights.runtime = serde_json::from_value(serde_json::json!({
        "backends": ["metal"], "checkpoint_dir": true, "companions": [],
        "default_max_ctx": 8192, "default_max_batch": 1,
        "optional_towers": {
            "vision": {"weight_bytes": 300, "workspace_bytes": 30, "default": true},
            "audio": {"weight_bytes": 600, "workspace_bytes": 60, "default": false}
        }
    }))
    .unwrap();
    let sup = installed_catalog_supervisor(dir.path(), model, "metal");
    for (vision, audio, expected_vision, expected_audio) in [
        (None, None, true, false),
        (Some(false), Some(false), false, false),
        (Some(true), Some(false), true, false),
        (Some(false), Some(true), false, true),
        (Some(true), Some(true), true, true),
    ] {
        let spec = SpawnSpec {
            model: "embeddinggemma-2".into(),
            artifact: Some("q8".into()),
            vision,
            audio,
            ..Default::default()
        };
        let config = sup.preview_config(spec).await.unwrap();
        let parsed: toml::Value = toml::from_str(&config).unwrap();
        assert!(parsed.get("mmproj").is_none() && parsed.get("audio_mmproj").is_none());
        assert_eq!(parsed["vision"].as_bool(), Some(expected_vision));
        assert_eq!(parsed["audio"].as_bool(), Some(expected_audio));
        let projected = sup.project_config_text(&config).unwrap();
        assert_eq!(
            (projected.vision, projected.audio),
            (expected_vision, expected_audio)
        );
        // Native saved settings must consume the same projection, not infer
        // vision from mmproj presence (bundled towers deliberately have none).
        sup.write_config_file_deferred(18100, &config, None)
            .unwrap();
        let native = crate::native_endpoints::projection(&sup, 18100).unwrap();
        assert_eq!(native["settings"]["vision"], expected_vision);
        assert_eq!(native["settings"]["audio"], expected_audio);
        let model = sup.registry.catalog_of("embeddinggemma-2").unwrap();
        let bytes = crate::estimate::towers_bytes_for(
            model,
            &sup.registry,
            model.artifact("q8"),
            expected_vision,
            audio,
        );
        assert_eq!(
            bytes,
            u64::from(expected_vision) * 330 + u64::from(expected_audio) * 660
        );
        let repeated = sup
            .preview_config(sup.spec_from_config_text(&config).unwrap())
            .await
            .unwrap();
        let reread = sup.project_config_text(&repeated).unwrap();
        assert_eq!(
            (reread.vision, reread.audio),
            (expected_vision, expected_audio)
        );
    }
}

#[tokio::test]
async fn invalid_metal_edits_never_replace_saved_configuration() {
    let dir = tempfile::tempdir().unwrap();
    let sup = installed_model_supervisor(dir.path(), "gemma-4-31b", None);
    let valid = sup
        .preview_config(SpawnSpec {
            model: "gemma-4-31b".into(),
            artifact: Some("mlx-4bit".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    let port = 18100;
    sup.write_config_file_deferred(port, &valid, None).unwrap();
    let bad = format!("{valid}\n[kv_offload]\nenabled = true\nram_gb = 8\nnvme_gb = 0\n");
    assert!(sup.write_config_file_deferred(port, &bad, None).is_err());
    assert!(
        sup.write_config_file(port, &bad, None, 100, None)
            .await
            .is_err()
    );
    assert_eq!(sup.read_config_file(port).unwrap().0, valid);
    assert!(!sup.is_serving(port).await);
}

/// Vision OFF has to reach the file as `vision = false`: the runner loads
/// a tower it finds beside the weights whenever the file names none, so
/// leaving the mmproj line out served images with the switch off. The
/// projection and the file-derived spec must both read the off back, and
/// a re-render from that spec must not resolve the tower again.
#[tokio::test]
async fn vision_off_is_written_read_back_and_survives_a_re_render() {
    let dir = tempfile::tempdir().unwrap();
    let sup = installed_model_supervisor(dir.path(), "qwen3.5-9b", None);
    let spec = |vision| SpawnSpec {
        model: "qwen3.5-9b".into(),
        artifact: Some("q8".into()),
        vision,
        ..Default::default()
    };
    let on = sup.preview_config(spec(None)).await.unwrap();
    let v: toml::Value = toml::from_str(&on).unwrap();
    assert!(v.get("mmproj").is_some(), "{on}");
    assert!(v.get("vision").is_none(), "{on}");

    let off = sup.preview_config(spec(Some(false))).await.unwrap();
    let v: toml::Value = toml::from_str(&off).unwrap();
    assert!(v.get("mmproj").is_none(), "{off}");
    assert_eq!(v["vision"].as_bool(), Some(false), "{off}");

    assert!(sup.project_config_text(&on).unwrap().vision);
    assert!(!sup.project_config_text(&off).unwrap().vision);
    let from_file = sup.spec_from_config_text(&off).unwrap();
    assert_eq!(from_file.vision, Some(false));
    assert_eq!(sup.spec_from_config_text(&on).unwrap().vision, None);
    let again = sup.preview_config(from_file).await.unwrap();
    let v: toml::Value = toml::from_str(&again).unwrap();
    assert!(v.get("mmproj").is_none(), "{again}");
    assert_eq!(v["vision"].as_bool(), Some(false), "{again}");
}

#[tokio::test]
async fn installed_non_speculative_models_honor_catalog_off() {
    for (model, artifact) in [
        ("bonsai-2-27b", "mlx-2bit"),
        ("gemma-4-31b", "mlx-4bit"),
        ("muse-glimmer-30b", "mlx-4bit"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let sup = installed_model_supervisor(dir.path(), model, None);
        let resolved = sup
            .resolve_model(model, Some(artifact), false, None, None)
            .await
            .unwrap();
        assert!(resolved.mtp.is_none(), "{model}");
        assert!(resolved.drafter.is_none(), "{model}");
        assert!(resolved.spec_desc.is_none(), "{model}");
        let request = SpawnSpec {
            model: model.into(),
            artifact: Some(artifact.into()),
            ..Default::default()
        };
        let preview = sup.preview_config(request.clone()).await.unwrap();
        let config: toml::Value = toml::from_str(&preview).unwrap();
        assert_eq!(config["spec"].as_str(), Some("off"), "{model}");
        assert!(config.get("mtp").is_none(), "{model}");
        sup.render_spec_config(18100, request, None).await.unwrap();
        // Deliberately enabling an unsupported mechanism must still fail.
        for policy in ["adaptive", "4"] {
            assert!(matches!(
                sup.resolve_model(model, Some(artifact), false, Some(policy), None)
                    .await,
                Err(SpawnError::Unsupported(_))
            ));
        }
    }
}

#[tokio::test]
async fn installed_speculative_model_default_off_does_not_load_a_drafter() {
    for policy in ["off", " OFF ", "false", "no", "none", "0"] {
        let dir = tempfile::tempdir().unwrap();
        let sup = installed_model_supervisor(dir.path(), "qwen3.8-27b", Some(policy));
        let resolve = |want| sup.resolve_model("qwen3.8-27b", Some("mlx-4bit"), false, want, None);
        let inherited = resolve(None).await.unwrap();
        assert!(inherited.mtp.is_none(), "{policy}");
        assert!(inherited.drafter.is_none(), "{policy}");
        assert_eq!(inherited.spec_desc.as_deref(), Some("off"), "{policy}");

        let enabled = resolve(Some("adaptive")).await.unwrap();
        assert!(enabled.mtp.is_some(), "explicit policy overrides {policy}");
        assert!(enabled.drafter.is_some());
        assert!(enabled.spec_desc.unwrap().contains("adaptive"));

        let disabled = resolve(Some("off")).await.unwrap();
        assert!(disabled.mtp.is_none());
        assert_eq!(disabled.spec_desc.as_deref(), Some("off"));
    }
}

#[tokio::test]
async fn automatic_port_skips_saved_loading_and_unrelated_listeners() {
    let dir = tempfile::tempdir().unwrap();
    let socket = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let base = socket.local_addr().unwrap().port();
    let sup = Supervisor::new(
        SpawnDefaults {
            runner_bin: None,
            runners_dir: dir.path().join("runners"),
            device: "metal".into(),
            kernel_pack: None,
            models_dirs: vec![],
            logs_dir: dir.path().join("logs"),
            work_dir: dir.path().into(),
            base_port: base,
            health_timeout: Duration::from_secs(1),
        },
        Arc::new(crate::registry::Registry::new(dir.path().join("models"))),
        None,
        None,
    );
    let first = sup.allocate_port().await.unwrap();
    assert_ne!(first, base, "never take over another service's listener");
    let config = sup.server_config_path(first);
    std::fs::create_dir_all(config.parent().unwrap()).unwrap();
    std::fs::write(&config, "# saved endpoint fixture\n").unwrap();
    let second = sup.allocate_port().await.unwrap();
    assert_ne!(second, first, "a stopped model's address stays reserved");
    sup.spawning.lock().unwrap().insert(second);
    let third = sup.allocate_port().await.unwrap();
    assert!(![base, first, second].contains(&third));
    assert_eq!(
        std::fs::read_to_string(config).unwrap(),
        "# saved endpoint fixture\n"
    );
    assert!(socket.local_addr().is_ok(), "unrelated listener stays open");
}

/// A refusal that does not name what it is refusing over sent a user
/// hunting for an hour. The blocker has to survive into the message.
#[test]
fn a_taken_port_says_what_is_holding_it() {
    let sock = "/run/user/1000/paddock/runner-11540.sock";
    let msg = SpawnError::PortTaken(11540, format!("something is listening on {sock}")).to_string();
    assert!(msg.contains("11540"), "{msg}");
    assert!(
        msg.contains(sock),
        "the operator cannot act on what is not named: {msg}"
    );

    let msg = SpawnError::PortTaken(11540, "this manager has a runner on it, pid 4242".into())
        .to_string();
    assert!(msg.contains("pid 4242"), "{msg}");
}

fn bare_record(pid: u32) -> Record {
    Record {
        origin: Origin::Adopted,
        child: None,
        model: None,
        spec_desc: None,
        pid,
        pinned: false,
        spec: None,
        api_key: None,
    }
}

/// `list()` and `configured()` answer "is anything on this port" for two
/// different surfaces, and when they disagreed the endpoint rendered on
/// neither. One rule, both callers.
#[test]
fn a_port_counts_as_occupied_from_either_side_alone() {
    let mut recs = HashMap::new();
    assert!(!port_has_endpoint(&recs, &[], 11540), "nothing anywhere");

    // Socket only: a runner we did not start, or one that outlived our
    // record. This is the case that used to satisfy `configured().running`
    // while producing no runner row at all.
    assert!(port_has_endpoint(&recs, &[11540], 11540));

    // Record only: ours, still booting, socket not up yet.
    recs.insert(11540, bare_record(4242));
    assert!(port_has_endpoint(&recs, &[], 11540));
    assert!(port_has_endpoint(&recs, &[11540], 11540));

    // Neighbouring ports are not implicated by either signal.
    assert!(!port_has_endpoint(&recs, &[11540], 11541));
}

/// The zombie-record rule, which had no rule before: quiet is not gone.
#[test]
fn a_silent_record_is_only_forgotten_when_it_is_provably_gone() {
    // Gone: nothing enumerates and the process we launched has exited, or
    // there was never a process of ours to begin with (adopted/attached).
    assert!(silent_record_is_gone(false, ChildState::Exited));
    assert!(silent_record_is_gone(false, ChildState::NoHandle));

    // Booting: our child is alive, its socket is not up yet. Dropping this
    // record strands the process handle and we could never stop it again.
    assert!(!silent_record_is_gone(false, ChildState::Alive));

    // Hung: the socket is still there but identify does not answer. That is
    // a real state an operator has to be able to see, so it keeps its row.
    assert!(!silent_record_is_gone(true, ChildState::Alive));
    assert!(!silent_record_is_gone(true, ChildState::Exited));
    assert!(!silent_record_is_gone(true, ChildState::NoHandle));
}

#[test]
fn version_dirs_order_numerically_not_lexically() {
    assert!(parse_version_dir("1.10.0").unwrap() > parse_version_dir("1.9.0").unwrap());
    assert!(parse_version_dir("2.0").unwrap() > parse_version_dir("1.99.99").unwrap());
    assert!(parse_version_dir("v1.2.3").is_none());
    assert!(parse_version_dir("1.2.3-rc1").is_none());
    assert!(parse_version_dir("").is_none());
}

#[test]
fn newest_artifact_wins_and_binaryless_dirs_are_skipped() {
    let exe_name = if cfg!(windows) {
        "paddock-runner.exe"
    } else {
        "paddock-runner"
    };
    let dir = std::env::temp_dir().join(format!("paddock-runners-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for v in ["1.4.0", "1.10.2", "1.9.9"] {
        std::fs::create_dir_all(dir.join(v)).unwrap();
        std::fs::write(dir.join(v).join(exe_name), b"stub").unwrap();
    }
    // newer version dir but no executable inside - must not be elected
    std::fs::create_dir_all(dir.join("2.0.0")).unwrap();
    std::fs::create_dir_all(dir.join("not-a-version")).unwrap();

    let (v, bin) = newest_runner_artifact(&dir).expect("an artifact");
    assert_eq!(v, "1.10.2");
    assert!(bin.ends_with(std::path::Path::new("1.10.2").join(exe_name)));
    let _ = std::fs::remove_dir_all(dir);
}

/// Every key the renderer writes must be DECLARED owned, or `merge_owned_keys`
/// treats it as hand-edited state: the manager would then be unable to change
/// or clear it through the Simple tab, silently and only for that one key.
///
/// Read off the source rather than by rendering, so a key is caught the moment
/// it is typed - no spec has to be able to reach it first.
#[test]
fn render_emits_only_owned_keys() {
    let src = include_str!("../supervisor.rs");
    let start = src.find("fn render_server_config").expect("the renderer");
    // its body ends where the next item at impl indentation begins
    let rest = &src[start..];
    let end = rest[1..]
        .find("\n    /// ")
        .map(|i| i + 1)
        .unwrap_or(rest.len());
    let body = &rest[..end];

    let mut missing: Vec<&str> = Vec::new();
    for (i, _) in body.match_indices("t.insert(\"") {
        let after = &body[i + "t.insert(\"".len()..];
        let key = &after[..after.find('"').expect("a closed key literal")];
        if !OWNED_CONFIG_KEYS.contains(&key) {
            missing.push(key);
        }
    }
    assert!(
        missing.is_empty(),
        "render_server_config writes {missing:?}, which OWNED_CONFIG_KEYS does not declare - \
         add them there or the Simple tab can never clear them"
    );
    // and the scan actually found the renderer, not an empty slice
    assert!(
        body.contains("t.insert(\"model\""),
        "the key scan matched nothing - the body split moved"
    );
}

/// The `[forensics]` owned key round-trips exactly as render writes it and
/// project reads it - the two halves of the Simple-tab contract. The
/// renderer normalizes a bare `{enabled:true}` to the product default; the
/// projector must read every field back. A hand-set scope survives.
#[test]
fn forensics_block_round_trips_render_shape_and_project_shape() {
    // What render_server_config serializes for a bare enable.
    let normalized = ForensicsSpec {
        enabled: true,
        auto: Some("all".into()),
        tool: Some(true),
        device: None,
    };
    let text = toml::to_string_pretty(&toml::Value::try_from(&normalized).unwrap()).unwrap();
    assert!(text.contains("enabled = true"), "{text}");
    assert!(text.contains("auto = \"all\""), "{text}");
    assert!(text.contains("tool = true"), "{text}");
    assert!(
        !text.contains("device"),
        "device omitted when sharing the model GPU: {text}"
    );

    // What project_config_text reads back out of a `[forensics]` block -
    // including a hand-set scope and a cross-GPU device pin.
    let file = "[forensics]\nenabled = true\nauto = \"images\"\ntool = false\ndevice = 1\n";
    let v: toml::Value = toml::from_str(file).unwrap();
    let parsed: ForensicsSpec = v.get("forensics").cloned().unwrap().try_into().unwrap();
    assert!(parsed.enabled);
    assert_eq!(parsed.auto.as_deref(), Some("images"));
    assert_eq!(parsed.tool, Some(false));
    assert_eq!(parsed.device, Some(1));
}

/// `[kv_offload]` must survive the render/project round trip, and the two
/// halves of the disk tier must travel together: a path with no budget or
/// a budget with no path arms nothing and warns at every start, so the
/// renderer never writes half a pair.
#[test]
fn kv_offload_block_round_trips_and_the_disk_budget_stands_alone() {
    let full = KvOffloadSpec {
        enabled: true,
        ram_gb: 24.0,
        nvme_gb: 200.0,
        nvme_path: Some("D:/paddock-cache".into()),
    };
    let text = toml::to_string_pretty(&toml::Value::try_from(&full).unwrap()).unwrap();
    assert!(text.contains("enabled = true"), "{text}");
    assert!(text.contains("ram_gb = 24.0"), "{text}");
    assert!(text.contains("nvme_gb = 200.0"), "{text}");
    assert!(text.contains("nvme_path"), "{text}");

    // RAM only: the disk keys stay out of the file entirely rather than
    // appearing as zeroes a reader would have to interpret
    let ram_only = KvOffloadSpec {
        enabled: true,
        ram_gb: 8.0,
        ..Default::default()
    };
    let text = toml::to_string_pretty(&toml::Value::try_from(&ram_only).unwrap()).unwrap();
    assert!(text.contains("ram_gb = 8.0"), "{text}");
    assert!(
        !text.contains("nvme_gb"),
        "an unset disk budget is absent, not 0: {text}"
    );
    assert!(!text.contains("nvme_path"), "{text}");

    // a disk budget with no folder is complete on its own - the runner
    // defaults the location, so this is the commonest shape and must not
    // be mistaken for half a tier
    let no_path = KvOffloadSpec {
        enabled: true,
        ram_gb: 8.0,
        nvme_gb: 64.0,
        nvme_path: None,
    };
    let text = toml::to_string_pretty(&toml::Value::try_from(&no_path).unwrap()).unwrap();
    assert!(
        text.contains("nvme_gb = 64.0"),
        "the budget survives on its own: {text}"
    );
    assert!(
        !text.contains("nvme_path"),
        "no folder means no key: {text}"
    );

    // and it reads back out of a hand-written file
    let file = "[kv_offload]\nenabled = true\nram_gb = 12.5\nnvme_gb = 64.0\n\
                nvme_path = \"/var/cache/paddock\"\n";
    let v: toml::Value = toml::from_str(file).unwrap();
    let parsed: KvOffloadSpec = v.get("kv_offload").cloned().unwrap().try_into().unwrap();
    assert!(parsed.enabled);
    assert_eq!(parsed.ram_gb, 12.5);
    assert_eq!(parsed.nvme_gb, 64.0);
    assert_eq!(parsed.nvme_path.as_deref(), Some("/var/cache/paddock"));
}

/// The backfill a legacy endpoint gets on its next start: additive only,
/// appended after an array-of-tables (where a bare key could not go), and
/// never written twice.
#[test]
fn stamping_adds_the_block_once_and_changes_nothing_else() {
    let dir = std::env::temp_dir().join(format!("pd-stamp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("11540.toml");
    let before = "\
# a note the operator wrote
model = 'E:\\models\\Tiny-Q8_0.gguf'
max_ctx = 4096

[[mcp_servers]]
server_label = \"tic\"
";
    std::fs::write(&path, before).unwrap();
    let spec = SpawnSpec {
        model: "tiny".into(),
        artifact: Some("q8".into()),
        ..Default::default()
    };
    Supervisor::stamp_catalog_identity(&path, &spec);

    let after = std::fs::read_to_string(&path).unwrap();
    let v: toml::Value = toml::from_str(&after).unwrap();
    assert_eq!(v["catalog"]["model"].as_str(), Some("tiny"));
    assert_eq!(v["catalog"]["artifact"].as_str(), Some("q8"));
    // everything the operator had is untouched, comment included
    assert_eq!(v["model"].as_str(), Some(r"E:\models\Tiny-Q8_0.gguf"));
    assert_eq!(v["max_ctx"].as_integer(), Some(4096));
    assert_eq!(v["mcp_servers"][0]["server_label"].as_str(), Some("tic"));
    assert!(after.contains("# a note the operator wrote"));

    // a second start must not touch it, and a path-shaped model has no
    // identity to record
    Supervisor::stamp_catalog_identity(&path, &spec);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), after);
    std::fs::write(&path, before).unwrap();
    Supervisor::stamp_catalog_identity(
        &path,
        &SpawnSpec {
            model: r"E:\models\Tiny-Q8_0.gguf".into(),
            ..Default::default()
        },
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), before);
    let _ = std::fs::remove_dir_all(dir);
}

/// The CLI's `switch` changes one field and resends the rest, which only
/// works if a spec survives serde in both directions.
///
/// It used to send just model/max_ctx/max_batch, and the switch route reads
/// an absent OWNED key as "cleared" - so the verb silently stripped an
/// endpoint's kv_cache_dtype, spec policy, MCP connectors and web-search
/// settings for the crime of not mentioning them. The verb now rebuilds its
/// request from `GET /api/servers/{port}/file`'s `spec`, so anything lost
/// in this round trip is lost on every swap.
#[test]
fn a_spec_round_trips_so_a_swap_can_keep_what_it_did_not_mention() {
    let original = SpawnSpec {
        model: "tiny".into(),
        host: Some(std::net::Ipv4Addr::LOCALHOST.into()),
        max_ctx: Some(8192),
        max_batch: Some(4),
        kv_cache_dtype: Some("f16".into()),
        spec_policy: Some("off".into()),
        api_key: Some("pd-keepme".into()),
        web_search_provider: Some("brave".into()),
        mcp_servers: vec![serde_json::json!({ "server_label": "tic" })],
        ..Default::default()
    };
    let json = serde_json::to_value(&original).expect("a spec must serialize");
    // The wire name the switch route reads, not the Rust field name.
    assert_eq!(
        json["spec"].as_str(),
        Some("off"),
        "spec_policy must serialize as `spec`"
    );

    let back: SpawnSpec = serde_json::from_value(json).expect("and deserialize");
    assert_eq!(back.host, Some(std::net::Ipv4Addr::LOCALHOST.into()));
    // the fields the old verb dropped
    assert_eq!(back.kv_cache_dtype.as_deref(), Some("f16"));
    assert_eq!(back.spec_policy.as_deref(), Some("off"));
    assert_eq!(back.api_key.as_deref(), Some("pd-keepme"));
    assert_eq!(back.web_search_provider.as_deref(), Some("brave"));
    assert_eq!(back.mcp_servers.len(), 1, "connectors must survive a swap");
    // and the envelope, which the verb may legitimately override
    assert_eq!(back.max_ctx, Some(8192));
    assert_eq!(back.max_batch, Some(4));
}

/// The upgrade path every existing endpoint takes: a file written before
/// the `[catalog]` block existed has none, and the first save has to add one.
///
/// This is the exact shape `merge_owned_keys` warns about - inserting a new
/// item into a document that already ends in an array-of-tables, where TOML
/// would read a naively-appended key as a member of that last table. A
/// config with MCP servers attached is not an edge case, so the merge is
/// pinned here rather than trusted.
#[test]
fn merge_adds_a_catalog_block_to_a_file_that_ends_in_mcp_servers() {
    let current = "\
model = 'E:\\models\\Tiny-Q8_0.gguf'
max_ctx = 4096

[[mcp_servers]]
server_label = \"tic\"
server_url = \"https://mcp.tic.io\"
";
    // the render re-emits mcp_servers because the spec still has them -
    // absent in the render would mean the operator turned them off
    let rendered = "\
model = 'E:\\models\\Tiny-Q8_0.gguf'
max_ctx = 8192

[catalog]
model = \"tiny\"
artifact = \"q8\"

[[mcp_servers]]
server_label = \"tic\"
server_url = \"https://mcp.tic.io\"
";
    let out = merge_owned_keys(current, rendered).unwrap();
    let v: toml::Value = toml::from_str(&out).unwrap();
    assert_eq!(v["catalog"]["model"].as_str(), Some("tiny"));
    assert_eq!(v["catalog"]["artifact"].as_str(), Some("q8"));
    assert_eq!(v["max_ctx"].as_integer(), Some(8192));
    // the block landed as its own table, not swallowed into mcp_servers
    assert_eq!(v["mcp_servers"].as_array().map(Vec::len), Some(1));
    assert_eq!(v["mcp_servers"][0]["server_label"].as_str(), Some("tic"));
    assert!(
        v["mcp_servers"][0].get("model").is_none(),
        "catalog keys leaked into the MCP entry"
    );
}

/// Absent-in-render means DELETE for every owned key, and `catalog` is no
/// exception: point an endpoint at a GGUF the catalog does not know and its
/// stale identity has to go, or the editor keeps offering a model that is
/// no longer being served.
#[test]
fn merge_clears_a_catalog_block_the_render_dropped() {
    let current =
        "model = \"/models/old.gguf\"\n\n[catalog]\nmodel = \"tiny\"\nartifact = \"q8\"\n";
    let rendered = "model = \"/models/imported.gguf\"\n";
    let out = merge_owned_keys(current, rendered).unwrap();
    let v: toml::Value = toml::from_str(&out).unwrap();
    assert_eq!(v["model"].as_str(), Some("/models/imported.gguf"));
    assert!(
        v.get("catalog").is_none(),
        "the catalog block should have been cleared"
    );
}

#[test]
fn merge_keeps_foreign_keys_and_clears_owned_ones() {
    let current = "\
# my own note
model = \"/models/old.gguf\"
max_ctx = 4096
mmproj = \"/models/tower.gguf\"
log_file = \"/tmp/mine.log\"
";
    // vision turned off (no mmproj), context raised, a flag we do not own
    let rendered = "model = \"/models/new.gguf\"\nmax_ctx = 8192\n";
    let out = merge_owned_keys(current, rendered).unwrap();
    let v: toml::Value = toml::from_str(&out).unwrap();
    assert_eq!(v["model"].as_str(), Some("/models/new.gguf"));
    assert_eq!(v["max_ctx"].as_integer(), Some(8192));
    // absent in the render = off, not "leave the old one"
    assert!(v.get("mmproj").is_none(), "mmproj should have been cleared");
    // never ours, never touched
    assert_eq!(v["log_file"].as_str(), Some("/tmp/mine.log"));
    assert!(
        out.contains("# my own note"),
        "the user's comment should survive"
    );
}

/// What was chosen for the model goes with it, and what was set for the endpoint
/// stays. Another build is the same model, and so is that of a file from before
/// the catalog block, known by its weights.
#[tokio::test]
async fn another_model_leaves_the_old_ones_keys_behind() {
    let dir = tempfile::tempdir().unwrap();
    let sup = installed_model_supervisor_on(dir.path(), "qwen3.5-9b", None, "cuda");
    let mut builds = Vec::new();
    for build in ["q8", "q4"] {
        let spec = SpawnSpec {
            model: "qwen3.5-9b".into(),
            artifact: Some(build.into()),
            ..Default::default()
        };
        builds.push(sup.render_spec_config(18100, spec, None).await.unwrap());
    }
    let set = MODEL_CONFIG_KEYS.join(" = 1\n");
    let file = format!("trusted_proxy = true\n{set} = 1\n{}", builds[0]);
    let older = file.split("[catalog]").next().unwrap();
    let kept = |text: &str| {
        let v: toml::Value = toml::from_str(text).unwrap();
        assert_eq!(v["trusted_proxy"].as_bool(), Some(true));
        let there = |key: &&&str| v.get(**key).is_some();
        MODEL_CONFIG_KEYS.iter().filter(there).count()
    };
    let left = |file: &str, rendered: &str| kept(&sup.laid_over(file, rendered).unwrap());
    let (another, all) = ("model = \"/another.gguf\"\n", MODEL_CONFIG_KEYS.len());
    assert_eq!((left(&file, another), left(older, another)), (0, 0));
    let q4 = (left(&file, &builds[1]), left(older, &builds[1]));
    assert_eq!(q4, (all, all));

    // so too in a save. There the FP8 planes stay for a spec of the same model that
    // names no build (none are installed here), and go with one that names a build,
    // the file's own as well, or another model: it would have asked for them
    let path = sup.server_config_path(18100);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let weights = dir.path().join("another.gguf");
    std::fs::write(&weights, b"x").unwrap();
    for (model, build, left) in [
        ("qwen3.5-9b", None, None),
        ("qwen3.5-9b", Some("q8"), Some(all)),
        ("qwen3.5-9b", Some("q4"), Some(all)),
        (weights.to_str().unwrap(), None, Some(0)),
    ] {
        std::fs::write(&path, format!("fp8_native = \"/fp8\"\n{file}")).unwrap();
        let spec = SpawnSpec {
            model: model.into(),
            artifact: build.map(str::to_owned),
            ..Default::default()
        };
        let saved = sup.write_spec_config(18100, spec, None).await;
        let Some(left) = left else {
            let refused = saved.unwrap_err();
            assert!(refused.contains("no FP8 snapshot"), "{refused}");
            continue;
        };
        saved.unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("fp8_native"), "{text}");
        assert_eq!(kept(&text), left, "{model}");
    }
}

/// `no_spec` is the older spelling of spec = "off", and the runner refuses a
/// file with no_spec = true beside a policy that is not off. So a rendered
/// policy takes its place, and a render that names none leaves it.
#[test]
fn merge_lets_a_rendered_policy_replace_the_older_no_spec() {
    let current = "model = \"/m.gguf\"\nno_spec = true\n";
    let keys = |rendered: &str| {
        let out = merge_owned_keys(current, rendered).unwrap();
        let v: toml::Value = toml::from_str(&out).unwrap();
        (
            v.get("spec").and_then(|s| s.as_str().map(str::to_owned)),
            v.get("no_spec").and_then(toml::Value::as_bool),
        )
    };
    assert_eq!(
        keys("model = \"/m.gguf\"\nspec = \"on\"\n"),
        (Some("on".into()), None)
    );
    assert_eq!(keys("model = \"/m.gguf\"\n"), (None, Some(true)));
    // and an edit starts from what it says: the form shows Off, and sends it
    let dir = tempfile::tempdir().unwrap();
    let sup = installed_model_supervisor_on(dir.path(), "qwen3.5-9b", None, "cuda");
    let spec = sup.spec_from_config_text(current).unwrap();
    assert_eq!(spec.spec_policy.as_deref(), Some("off"));
}

/// What an edit needs: a free port, a spec as the Simple tab sends it, and a
/// supervisor on which `switch` writes the endpoint's file and then starts the
/// test's own binary, which knows no --config and exits at once.
fn editing(dir: &Path) -> (Supervisor, u16, impl Fn(usize) -> SpawnSpec + use<>) {
    let mut sup = installed_model_supervisor_on(dir, "qwen3.5-9b", None, "cuda");
    sup.defaults.runner_bin = Some(std::env::current_exe().unwrap());
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = port.local_addr().unwrap().port();
    let spec = |max_ctx| SpawnSpec {
        model: "qwen3.5-9b".into(),
        artifact: Some("q8".into()),
        max_ctx: Some(max_ctx),
        vision: Some(false),
        ..Default::default()
    };
    (sup, port, spec)
}

/// The record of a running model that was started with `spec`.
fn running(spec: SpawnSpec) -> Record {
    Record {
        origin: Origin::Own,
        child: None,
        model: None,
        spec_desc: None,
        pid: 0,
        pinned: false,
        api_key: spec.api_key.clone(),
        spec: Some(spec),
    }
}

/// A save from the Simple tab brings a `SpawnSpec`, and the endpoint's file may
/// say more: a bind address the form does not show, and keys that no spec has.
/// They stay, in the deferred save and in the applied one, which write the text
/// that the edit page's preview shows. What the spec does say changes with it.
#[tokio::test]
async fn a_save_keeps_what_the_file_says_beside_the_spec() {
    let dir = tempfile::tempdir().unwrap();
    let (sup, port, spec) = editing(dir.path());
    let render = |over| sup.render_spec_config(port, spec(8192), over);
    let path = sup.write_spec_config(port, spec(4096), None).await.unwrap();
    let first = std::fs::read_to_string(&path).unwrap();
    let by_hand = first.replace(r#"host = "0.0.0.0""#, r#"host = "127.0.0.1""#);
    assert_ne!(by_hand, first);
    let by_hand = format!(
        "# behind nginx\ntrusted_proxy = true\nratelimit_per_minute = 60\ntemp = 0.5\n\
         api_key = \"pd-kept\"\n{by_hand}\n[moe_offload]\nenabled = true\n"
    );
    // the preview takes the page's text for the file, saved or not
    let preview = render(Some(&by_hand)).await.unwrap();
    let v: toml::Value = toml::from_str(&preview).unwrap();
    assert_eq!(v["max_ctx"].as_integer(), Some(8192));
    assert_eq!(v["host"].as_str(), Some("127.0.0.1"));
    assert_eq!(v["api_key"].as_str(), Some("pd-kept"));
    assert_eq!(v["trusted_proxy"].as_bool(), Some(true));
    assert_eq!(v["ratelimit_per_minute"].as_integer(), Some(60));
    assert_eq!(v["temp"].as_float(), Some(0.5));
    assert_eq!(v["moe_offload"]["enabled"].as_bool(), Some(true));
    assert!(preview.contains("# behind nginx"), "{preview}");

    // the file goes before what the running model was started with: it may hold
    // an edit that was saved without a restart
    std::fs::write(&path, &by_hand).unwrap();
    let older = SpawnSpec {
        host: Some(std::net::Ipv4Addr::UNSPECIFIED.into()),
        api_key: Some("pd-older".into()),
        ..spec(4096)
    };
    sup.records.lock().await.insert(port, running(older));
    assert_eq!(render(None).await.unwrap(), preview);
    sup.records.lock().await.clear();

    sup.write_spec_config(port, spec(8192), None).await.unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), preview);

    std::fs::write(&path, &by_hand).unwrap();
    let started = sup.switch(port, spec(8192), 1000, None).await;
    assert!(started.is_err(), "the stand-in runner cannot serve");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), preview);

    // as Notepad saves it
    let windows = format!("\u{feff}{}", by_hand.replace('\n', "\r\n"));
    std::fs::write(&path, windows).unwrap();
    sup.write_spec_config(port, spec(8192), None).await.unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(toml::from_str::<toml::Value>(&text).unwrap(), v);
}

/// A config that cannot say who the endpoint is refuses both saves: a slip in it
/// is not an open address and no key. An address where the manager could not see
/// the model come up refuses the applied one. Neither stops the running model,
/// and the file stays as it is.
#[tokio::test]
async fn an_edit_that_cannot_be_made_leaves_the_model_serving() {
    let dir = tempfile::tempdir().unwrap();
    let (sup, port, spec) = editing(dir.path());
    let path = sup.write_spec_config(port, spec(4096), None).await.unwrap();
    let file = std::fs::read_to_string(&path).unwrap();
    let at = |host| file.replace("0.0.0.0", host);
    for (text, why) in [
        (at("localhost"), "invalid endpoint bind address"),
        (file.replace("max_ctx = ", "max_ctx = ="), "does not parse"),
        ("# to be filled in\n".to_owned(), "names no model"),
        (at("192.0.2.7"), "listens on 192.0.2.7 alone"),
    ] {
        std::fs::write(&path, &text).unwrap();
        sup.records.lock().await.insert(port, running(spec(4096)));
        let refused = sup.switch(port, spec(8192), 1000, None).await.unwrap_err();
        assert!(refused.contains(why), "{refused}");
        assert!(sup.records.lock().await.contains_key(&port), "{why}");
        if !why.contains("alone") {
            let refused = sup.write_spec_config(port, spec(8192), None).await;
            assert!(refused.unwrap_err().contains(why), "{why}");
        }
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
    }
}

/// An applied edit issues an API key where the endpoint has none, but not where
/// it does without: the runner takes a key before `no_auth`, and behind a proxy it
/// asks every caller for it. Nobody would have it.
#[tokio::test]
async fn an_edit_issues_no_key_to_an_endpoint_that_does_without() {
    let dir = tempfile::tempdir().unwrap();
    let (sup, port, spec) = editing(dir.path());
    let path = sup.write_spec_config(port, spec(4096), None).await.unwrap();
    let file = std::fs::read_to_string(&path).unwrap();
    assert!(!file.contains("api_key"), "{file}");
    for (extra, host, issued) in [
        ("", "0.0.0.0", true),
        ("no_auth = false\n", "0.0.0.0", true),
        ("no_auth = true\n", "0.0.0.0", false),
        ("trusted_proxy = true\n", "127.0.0.1", false),
    ] {
        let text = format!("{extra}{}", file.replace("0.0.0.0", host));
        std::fs::write(&path, text).unwrap();
        let started = sup.switch(port, spec(8192), 1000, None).await;
        assert!(started.is_err(), "the stand-in runner cannot serve");
        let text = std::fs::read_to_string(&path).unwrap();
        let v: toml::Value = toml::from_str(&text).unwrap();
        assert_eq!(v["max_ctx"].as_integer(), Some(8192));
        assert_eq!(v.get("api_key").is_some(), issued, "{extra}{host}");
    }
}

/// The positional trap: a new scalar appended to a document that ends in an
/// array-of-tables reads as a member of the last table. The merge must notice
/// and fall back rather than hand back text whose MEANING changed.
#[test]
fn merge_falls_back_rather_than_mangle_a_trailing_table() {
    let current = "model = \"/m.gguf\"\n\n[[mcp_servers]]\nserver_label = \"github\"\n";
    let rendered =
        "model = \"/m.gguf\"\nmax_ctx = 8192\n\n[[mcp_servers]]\nserver_label = \"github\"\n";
    let out = merge_owned_keys(current, rendered).unwrap();
    let v: toml::Value = toml::from_str(&out).unwrap();
    // max_ctx is a ROOT key, not a field of the mcp_servers entry
    assert_eq!(v["max_ctx"].as_integer(), Some(8192));
    assert_eq!(v["mcp_servers"].as_array().map(Vec::len), Some(1));
    assert!(v["mcp_servers"][0].get("max_ctx").is_none());
}

/// EmbeddingGemma 2's towers are two artifacts with two switches: the picture
/// tower rides `mmproj` by default, the audio tower `audio_mmproj` only when
/// asked - and its off is SAID (`audio = false`), since the runner loads an
/// audio tower it finds beside the weights. All three shapes read back
/// through the projection and the file-derived spec, and re-render the same.
#[tokio::test]
async fn split_towers_render_by_their_own_switches_and_read_back() {
    let dir = tempfile::tempdir().unwrap();
    let sup = installed_model_supervisor_on(dir.path(), "embeddinggemma-2", None, "cuda");
    let spec = |vision, audio| SpawnSpec {
        model: "embeddinggemma-2".into(),
        artifact: Some("q8".into()),
        vision,
        audio,
        ..Default::default()
    };
    let parse = |text: &str| -> toml::Value { toml::from_str(text).unwrap() };
    let ends = |v: &toml::Value, key: &str, file: &str| {
        v.get(key)
            .and_then(toml::Value::as_str)
            .is_some_and(|p| p.ends_with(file))
    };
    let default = sup.preview_config(spec(None, None)).await.unwrap();
    let v = parse(&default);
    assert!(
        ends(&v, "mmproj", "embeddinggemma-2-mmproj-vision-BF16.gguf"),
        "{default}"
    );
    assert!(v.get("audio_mmproj").is_none(), "{default}");
    assert_eq!(v["audio"].as_bool(), Some(false), "{default}");

    let both = sup.preview_config(spec(None, Some(true))).await.unwrap();
    let v = parse(&both);
    assert!(
        ends(&v, "mmproj", "embeddinggemma-2-mmproj-vision-BF16.gguf"),
        "{both}"
    );
    assert!(
        ends(
            &v,
            "audio_mmproj",
            "embeddinggemma-2-mmproj-audio-BF16.gguf"
        ),
        "{both}"
    );
    assert!(v.get("audio").is_none(), "{both}");

    let audio_only = sup
        .preview_config(spec(Some(false), Some(true)))
        .await
        .unwrap();
    let v = parse(&audio_only);
    assert!(v.get("mmproj").is_none(), "{audio_only}");
    assert_eq!(v["vision"].as_bool(), Some(false), "{audio_only}");
    assert!(
        ends(
            &v,
            "audio_mmproj",
            "embeddinggemma-2-mmproj-audio-BF16.gguf"
        ),
        "{audio_only}"
    );

    for (text, vision, audio) in [
        (&default, true, false),
        (&both, true, true),
        (&audio_only, false, true),
    ] {
        let p = sup.project_config_text(text).unwrap();
        assert_eq!((p.vision, p.audio), (vision, audio), "{text}");
        let again = sup
            .preview_config(sup.spec_from_config_text(text).unwrap())
            .await
            .unwrap();
        let v = parse(&again);
        assert_eq!(v.get("mmproj").is_some(), vision, "{again}");
        assert_eq!(v.get("audio_mmproj").is_some(), audio, "{again}");
    }
}

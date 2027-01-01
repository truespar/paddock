//! Hy4.1-flash, the first model one server deals over two graphics cards:
//! publishing and election gates, not numerical qualification (the engine's
//! transcript, picture and draft gates hold that).
use super::*;

const MODEL: &str = "hy4.1-flash";
const FOLDER: &str = "Hy4.1-flash-NVFP4";
const REVISION: &str = "1e84bce5843fd80cb48d9bc0c8cfe9bc1b543be9";

#[test]
fn hy41_flash_is_pinned_complete_and_mirrored() {
    let reg = Registry::new("./models".into());
    let model = reg.catalog_of(MODEL).unwrap();
    assert_eq!(model.license.as_deref(), Some("tencent-hy"));
    let a = model.artifact("nvfp4").unwrap();
    assert_eq!(a.runtime.backends, ["cuda"]);
    assert!(a.runtime.checkpoint_dir && !a.runtime.experimental && a.default);
    assert_eq!(a.min_cc, Some([12, 0]));
    // tower and drafter ship inside the checkpoint
    assert_eq!(a.runtime.companions.as_deref(), Some(&[][..]));
    assert!(model.mtp_in_file);
    let source = a.source.as_ref().unwrap();
    assert_eq!(source.repo, "RadixArk/Hy4.1-flash-NVFP4");
    assert_eq!(source.revision, REVISION);
    assert_eq!(source.base_model, "tencent/Hy4.1-flash");
    assert_eq!(a.files.len(), 38);
    assert_eq!(a.total_size(), 227_015_748_174);
    for f in &a.files {
        let name = f.dest.strip_prefix(&format!("{FOLDER}/")).unwrap();
        assert!(name != ".gitattributes" && !name.ends_with(".py"));
        assert_eq!(f.sha256.len(), 64);
        assert_eq!(
            f.url,
            format!("https://models.truespar.io/models/RadixArk/{REVISION}/{FOLDER}/{name}")
        );
    }
    for name in (1..=28)
        .map(|s| format!("model-{s:05}-of-00028.safetensors"))
        // the licence asks for a copy with every distribution
        .chain(["LICENSE", "config.json", "chat_template.jinja"].map(String::from))
    {
        assert!(
            a.files.iter().any(|f| f.dest == format!("{FOLDER}/{name}")),
            "{name} missing"
        );
    }
}

/// The published shape is one card's: the two hold what the download holds,
/// less the tables that stay in the machine's memory, the tower twice.
#[test]
fn hy41_flash_is_dealt_over_two_cards() {
    let reg = Registry::new("./models".into());
    let a = reg.catalog_of(MODEL).unwrap().artifact("nvfp4").unwrap();
    assert_eq!(a.runtime.cards(), 2);
    let shape = a.shape.as_ref().unwrap();
    let tower = a.runtime.optional_towers.as_ref().unwrap();
    let tower = tower.vision.as_ref().unwrap();
    let on_cards = a.total_size() - a.runtime.host_bytes.unwrap() - tower.weight_bytes;
    let share = 2 * shape.weight_bytes;
    assert!(
        share > on_cards && share < on_cards / 100 * 105,
        "{share} on two cards of {on_cards}"
    );
    // what a token costs on a card: the sparse layers' rows and pooled keys
    let grows = shape.kv_layers.iter().filter(|l| l.window.is_none());
    let a_token: u64 = grows.map(|l| l.count * (l.k_dim + l.v_dim)).sum();
    assert_eq!(a_token, 8640);
    assert_eq!(shape.kv_layers.iter().map(|l| l.count).sum::<u64>(), 42);
}

#[test]
fn hy41_flash_runs_on_blackwell_cards_alone() {
    let reg = Registry::new("./models".into());
    let m = reg.catalog_of(MODEL).unwrap();
    let on = |cc| m.default_weights_for(cc).map(|a| a.id.as_str());
    assert_eq!(on(Some([12, 0])), Some("nvfp4"));
    assert!(m.default_weights_for_backend("metal", None).is_none());
    let old = m.default_weights_for(Some([8, 9]));
    assert!(old.is_none_or(|a| a.min_cc == Some([12, 0])));
}

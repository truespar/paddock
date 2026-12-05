//! The faces lane's gallery: collections, the people enrolled in them and
//! their face samples (embedding, box, landmarks, quality, an optional
//! crop), in a runner-local SQLite file - the source of truth the device
//! search index is rebuilt from. One connection behind a mutex; WAL journal;
//! foreign keys cascade a person's samples and a collection's people.

use std::path::Path;
use std::sync::Mutex;

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};

/// A collection's stored settings.
#[derive(Clone, Debug)]
pub struct CollectionRow {
    pub id: String,
    pub name: String,
    pub description: String,
    pub default_threshold: f64,
    pub metadata: Value,
    pub det_threshold: f64,
    pub det_nms: f64,
    pub det_selection: String,
    pub detection_revision: i64,
    pub search_profile: String,
    pub search_revision: i64,
    pub save_face_crops: bool,
    pub max_faces_per_person: i64,
    pub capacity_rows: i64,
    pub load_policy: String,
    pub model_id: String,
    pub model_digest: String,
    pub embedding_contract_id: String,
    pub created_at: String,
    pub updated_at: String,
    pub person_count: i64,
    pub face_count: i64,
}

#[derive(Clone, Debug)]
pub struct PersonRow {
    pub id: String,
    pub name: Option<String>,
    pub external_id: Option<String>,
    pub metadata: Value,
    pub face_count: i64,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Clone, Debug)]
pub struct FaceRow {
    pub rowid: i64,
    pub id: String,
    pub person_id: String,
    pub bbox: Value,
    pub landmarks: Value,
    pub detection_score: f64,
    pub quality: Value,
    pub embedding_source: String,
    pub has_crop: bool,
    pub created_at: String,
}

/// A face sample about to be stored.
pub struct NewFace {
    pub id: String,
    pub embedding: Vec<f32>,
    pub bbox: Value,
    pub landmarks: Value,
    pub detection_score: f64,
    pub quality: Value,
    pub crop: Option<Vec<u8>>,
}

#[derive(Debug)]
pub enum GalleryError {
    NotFound(&'static str, String),
    Conflict(&'static str, String),
    Db(String),
}

impl From<rusqlite::Error> for GalleryError {
    fn from(e: rusqlite::Error) -> Self {
        GalleryError::Db(e.to_string())
    }
}

pub struct Gallery {
    conn: Mutex<Connection>,
}

pub(crate) fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Micros, true)
}

fn blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn unblob(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn js(s: &str) -> Value {
    serde_json::from_str(s).unwrap_or(Value::Null)
}

const COLLECTION_COLS: &str = "c.id, c.name, c.description, c.default_threshold, c.metadata, c.det_threshold, \
    c.det_nms, c.det_selection, c.detection_revision, c.search_profile, c.search_revision, c.save_face_crops, \
    c.max_faces_per_person, c.capacity_rows, c.load_policy, c.model_id, c.model_digest, c.embedding_contract_id, \
    c.created_at, c.updated_at, \
    (SELECT COUNT(*) FROM persons p WHERE p.collection_id = c.id), \
    (SELECT COUNT(*) FROM faces f WHERE f.collection_id = c.id)";

fn collection_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<CollectionRow> {
    Ok(CollectionRow {
        id: r.get(0)?,
        name: r.get(1)?,
        description: r.get(2)?,
        default_threshold: r.get(3)?,
        metadata: js(&r.get::<_, String>(4)?),
        det_threshold: r.get(5)?,
        det_nms: r.get(6)?,
        det_selection: r.get(7)?,
        detection_revision: r.get(8)?,
        search_profile: r.get(9)?,
        search_revision: r.get(10)?,
        save_face_crops: r.get::<_, i64>(11)? != 0,
        max_faces_per_person: r.get(12)?,
        capacity_rows: r.get(13)?,
        load_policy: r.get(14)?,
        model_id: r.get(15)?,
        model_digest: r.get(16)?,
        embedding_contract_id: r.get(17)?,
        created_at: r.get(18)?,
        updated_at: r.get(19)?,
        person_count: r.get(20)?,
        face_count: r.get(21)?,
    })
}

const PERSON_COLS: &str = "p.id, p.name, p.external_id, p.metadata, \
    (SELECT COUNT(*) FROM faces f WHERE f.collection_id = p.collection_id AND f.person_id = p.id), \
    p.created_at, p.updated_at";

fn person_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<PersonRow> {
    Ok(PersonRow {
        id: r.get(0)?,
        name: r.get(1)?,
        external_id: r.get(2)?,
        metadata: js(&r.get::<_, String>(3)?),
        face_count: r.get(4)?,
        created_at: r.get(5)?,
        updated_at: r.get(6)?,
    })
}

const FACE_COLS: &str = "rowid, id, person_id, bbox, landmarks, detection_score, quality, embedding_source, \
    crop IS NOT NULL, created_at";

fn face_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<FaceRow> {
    Ok(FaceRow {
        rowid: r.get(0)?,
        id: r.get(1)?,
        person_id: r.get(2)?,
        bbox: js(&r.get::<_, String>(3)?),
        landmarks: r
            .get::<_, Option<String>>(4)?
            .map_or(Value::Null, |s| js(&s)),
        detection_score: r.get(5)?,
        quality: js(&r.get::<_, String>(6)?),
        embedding_source: r.get(7)?,
        has_crop: r.get::<_, i64>(8)? != 0,
        created_at: r.get(9)?,
    })
}

impl Gallery {
    pub fn open(path: &Path) -> Result<Self, GalleryError> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)
                .map_err(|e| GalleryError::Db(format!("{}: {e}", dir.display())))?;
        }
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000;
             CREATE TABLE IF NOT EXISTS collections (
               id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
               default_threshold REAL NOT NULL, metadata TEXT NOT NULL DEFAULT '{}',
               det_threshold REAL NOT NULL, det_nms REAL NOT NULL, det_selection TEXT NOT NULL,
               detection_revision INTEGER NOT NULL DEFAULT 1,
               search_profile TEXT NOT NULL, search_revision INTEGER NOT NULL DEFAULT 1,
               save_face_crops INTEGER NOT NULL, max_faces_per_person INTEGER NOT NULL,
               capacity_rows INTEGER NOT NULL, load_policy TEXT NOT NULL,
               model_id TEXT NOT NULL, model_digest TEXT NOT NULL, embedding_contract_id TEXT NOT NULL,
               created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS persons (
               collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
               id TEXT NOT NULL, name TEXT, external_id TEXT, metadata TEXT NOT NULL DEFAULT '{}',
               created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
               PRIMARY KEY (collection_id, id));
             CREATE TABLE IF NOT EXISTS faces (
               rowid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE,
               collection_id TEXT NOT NULL, person_id TEXT NOT NULL,
               embedding BLOB NOT NULL, bbox TEXT NOT NULL, landmarks TEXT,
               detection_score REAL NOT NULL, quality TEXT NOT NULL,
               embedding_source TEXT NOT NULL, crop BLOB, created_at TEXT NOT NULL,
               FOREIGN KEY (collection_id, person_id) REFERENCES persons(collection_id, id) ON DELETE CASCADE);
             CREATE INDEX IF NOT EXISTS faces_person ON faces(collection_id, person_id);
             CREATE TABLE IF NOT EXISTS monitors (
               id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
               enabled INTEGER NOT NULL, source_url_ciphertext TEXT NOT NULL,
               collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE RESTRICT,
               inference_fps REAL NOT NULL, match_threshold REAL, event_buffer_size INTEGER NOT NULL,
               confirm_frames INTEGER NOT NULL, absence_timeout_seconds REAL NOT NULL,
               cooldown_seconds REAL NOT NULL, emit_unknown INTEGER NOT NULL, preview_enabled INTEGER NOT NULL,
               created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
             CREATE INDEX IF NOT EXISTS monitors_collection ON monitors(collection_id, id);",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub(super) fn db(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn create_collection(&self, c: &CollectionRow) -> Result<CollectionRow, GalleryError> {
        let db = self.db();
        let n = db.execute(
            "INSERT OR IGNORE INTO collections (id, name, description, default_threshold, metadata, det_threshold,
               det_nms, det_selection, search_profile, save_face_crops, max_faces_per_person, capacity_rows,
               load_policy, model_id, model_digest, embedding_contract_id, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?17)",
            params![
                c.id, c.name, c.description, c.default_threshold, c.metadata.to_string(), c.det_threshold,
                c.det_nms, c.det_selection, c.search_profile, c.save_face_crops as i64, c.max_faces_per_person,
                c.capacity_rows, c.load_policy, c.model_id, c.model_digest, c.embedding_contract_id, now()
            ],
        )?;
        if n == 0 {
            return Err(GalleryError::Conflict(
                "collection_exists",
                format!("Collection '{}' already exists.", c.id),
            ));
        }
        drop(db);
        self.collection(&c.id)?
            .ok_or_else(|| GalleryError::Db("lost the new collection".into()))
    }

    pub fn collection(&self, id: &str) -> Result<Option<CollectionRow>, GalleryError> {
        Ok(self
            .db()
            .query_row(
                &format!("SELECT {COLLECTION_COLS} FROM collections c WHERE c.id = ?1"),
                [id],
                collection_row,
            )
            .optional()?)
    }

    pub fn collections(
        &self,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<CollectionRow>, GalleryError> {
        let db = self.db();
        let mut st = db.prepare(&format!(
            "SELECT {COLLECTION_COLS} FROM collections c WHERE c.id > ?1 ORDER BY c.id LIMIT ?2"
        ))?;
        let rows = st.query_map(params![after.unwrap_or(""), limit as i64], collection_row)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Store the patched settings (the caller merged them).
    pub fn update_collection(&self, c: &CollectionRow) -> Result<CollectionRow, GalleryError> {
        let n = self.db().execute(
            "UPDATE collections SET name = ?2, description = ?3, default_threshold = ?4, metadata = ?5,
               det_threshold = ?6, det_nms = ?7, det_selection = ?8, detection_revision = ?9,
               save_face_crops = ?10, max_faces_per_person = ?11, capacity_rows = ?12, load_policy = ?13,
               search_revision = ?14, updated_at = ?15 WHERE id = ?1",
            params![
                c.id, c.name, c.description, c.default_threshold, c.metadata.to_string(), c.det_threshold,
                c.det_nms, c.det_selection, c.detection_revision, c.save_face_crops as i64,
                c.max_faces_per_person, c.capacity_rows, c.load_policy, c.search_revision, now()
            ],
        )?;
        if n == 0 {
            return Err(GalleryError::NotFound("collection", c.id.clone()));
        }
        self.collection(&c.id)?
            .ok_or_else(|| GalleryError::NotFound("collection", c.id.clone()))
    }

    pub fn delete_collection(&self, id: &str) -> Result<bool, GalleryError> {
        Ok(self
            .db()
            .execute("DELETE FROM collections WHERE id = ?1", [id])?
            > 0)
    }

    /// A new person with their accepted samples, in one transaction.
    pub fn create_person(
        &self,
        cid: &str,
        p: &PersonRow,
        faces: &[NewFace],
    ) -> Result<(PersonRow, Vec<FaceRow>), GalleryError> {
        let mut db = self.db();
        let tx = db.transaction()?;
        let t = now();
        let n = tx.execute(
            "INSERT OR IGNORE INTO persons (collection_id, id, name, external_id, metadata, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6)",
            params![cid, p.id, p.name, p.external_id, p.metadata.to_string(), t],
        )?;
        if n == 0 {
            return Err(GalleryError::Conflict(
                "person_exists",
                format!("Person '{}' already exists.", p.id),
            ));
        }
        let rows = insert_faces(&tx, cid, &p.id, faces)?;
        tx.commit()?;
        drop(db);
        let person = self
            .person(cid, &p.id)?
            .ok_or_else(|| GalleryError::NotFound("person", p.id.clone()))?;
        Ok((person, rows))
    }

    pub fn add_faces(
        &self,
        cid: &str,
        pid: &str,
        faces: &[NewFace],
    ) -> Result<Vec<FaceRow>, GalleryError> {
        let mut db = self.db();
        let tx = db.transaction()?;
        let rows = insert_faces(&tx, cid, pid, faces)?;
        tx.execute(
            "UPDATE persons SET updated_at = ?3 WHERE collection_id = ?1 AND id = ?2",
            params![cid, pid, now()],
        )?;
        tx.commit()?;
        Ok(rows)
    }

    pub fn person(&self, cid: &str, pid: &str) -> Result<Option<PersonRow>, GalleryError> {
        Ok(self
            .db()
            .query_row(
                &format!(
                    "SELECT {PERSON_COLS} FROM persons p WHERE p.collection_id = ?1 AND p.id = ?2"
                ),
                [cid, pid],
                person_row,
            )
            .optional()?)
    }

    pub fn persons(
        &self,
        cid: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<PersonRow>, GalleryError> {
        let db = self.db();
        let mut st = db.prepare(&format!(
            "SELECT {PERSON_COLS} FROM persons p WHERE p.collection_id = ?1 AND p.id > ?2 ORDER BY p.id LIMIT ?3"
        ))?;
        let rows = st.query_map(params![cid, after.unwrap_or(""), limit as i64], person_row)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    pub fn update_person(&self, cid: &str, p: &PersonRow) -> Result<PersonRow, GalleryError> {
        let n = self.db().execute(
            "UPDATE persons SET name = ?3, external_id = ?4, metadata = ?5, updated_at = ?6
             WHERE collection_id = ?1 AND id = ?2",
            params![
                cid,
                p.id,
                p.name,
                p.external_id,
                p.metadata.to_string(),
                now()
            ],
        )?;
        if n == 0 {
            return Err(GalleryError::NotFound("person", p.id.clone()));
        }
        self.person(cid, &p.id)?
            .ok_or_else(|| GalleryError::NotFound("person", p.id.clone()))
    }

    /// Delete a person: the rowids of the samples that went with them.
    pub fn delete_person(&self, cid: &str, pid: &str) -> Result<Option<Vec<i64>>, GalleryError> {
        let mut db = self.db();
        let tx = db.transaction()?;
        let rowids: Vec<i64> = {
            let mut st =
                tx.prepare("SELECT rowid FROM faces WHERE collection_id = ?1 AND person_id = ?2")?;
            st.query_map([cid, pid], |r| r.get(0))?
                .collect::<Result<_, _>>()?
        };
        let n = tx.execute(
            "DELETE FROM persons WHERE collection_id = ?1 AND id = ?2",
            [cid, pid],
        )?;
        tx.commit()?;
        Ok((n > 0).then_some(rowids))
    }

    pub fn faces(
        &self,
        cid: &str,
        pid: &str,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<FaceRow>, GalleryError> {
        let db = self.db();
        let mut st = db.prepare(&format!(
            "SELECT {FACE_COLS} FROM faces WHERE collection_id = ?1 AND person_id = ?2 AND id > ?3 ORDER BY id LIMIT ?4"
        ))?;
        let rows = st.query_map(
            params![cid, pid, after.unwrap_or(""), limit as i64],
            face_row,
        )?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    pub fn face_crop(
        &self,
        cid: &str,
        pid: &str,
        fid: &str,
    ) -> Result<Option<Option<Vec<u8>>>, GalleryError> {
        Ok(self
            .db()
            .query_row(
                "SELECT crop FROM faces WHERE collection_id = ?1 AND person_id = ?2 AND id = ?3",
                [cid, pid, fid],
                |r| r.get::<_, Option<Vec<u8>>>(0),
            )
            .optional()?)
    }

    /// Delete one sample: its rowid when it existed.
    pub fn delete_face(
        &self,
        cid: &str,
        pid: &str,
        fid: &str,
    ) -> Result<Option<i64>, GalleryError> {
        let db = self.db();
        let rowid: Option<i64> = db
            .query_row(
                "SELECT rowid FROM faces WHERE collection_id = ?1 AND person_id = ?2 AND id = ?3",
                [cid, pid, fid],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(r) = rowid {
            db.execute("DELETE FROM faces WHERE rowid = ?1", [r])?;
        }
        Ok(rowid)
    }

    /// Every sample's (rowid, person, embedding): what the device index is
    /// built from.
    pub fn embeddings(&self, cid: &str) -> Result<Vec<(i64, String, Vec<f32>)>, GalleryError> {
        let db = self.db();
        let mut st =
            db.prepare("SELECT rowid, person_id, embedding FROM faces WHERE collection_id = ?1")?;
        let rows = st.query_map([cid], |r| {
            Ok((r.get(0)?, r.get(1)?, unblob(&r.get::<_, Vec<u8>>(2)?)))
        })?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// The face ids of rowids (the search answer's `matched_face_id`).
    pub fn face_ids(&self, rowids: &[i64]) -> Result<Vec<String>, GalleryError> {
        let db = self.db();
        let mut st = db.prepare("SELECT id FROM faces WHERE rowid = ?1")?;
        rowids
            .iter()
            .map(|r| {
                st.query_row([r], |row| row.get::<_, String>(0))
                    .map_err(GalleryError::from)
            })
            .collect()
    }

    pub fn person_face_count(&self, cid: &str, pid: &str) -> Result<i64, GalleryError> {
        Ok(self.db().query_row(
            "SELECT COUNT(*) FROM faces WHERE collection_id = ?1 AND person_id = ?2",
            [cid, pid],
            |r| r.get(0),
        )?)
    }
}

fn insert_faces(
    tx: &rusqlite::Transaction<'_>,
    cid: &str,
    pid: &str,
    faces: &[NewFace],
) -> Result<Vec<FaceRow>, GalleryError> {
    let t = now();
    let mut out = Vec::with_capacity(faces.len());
    for f in faces {
        tx.execute(
            "INSERT INTO faces (id, collection_id, person_id, embedding, bbox, landmarks, detection_score,
               quality, embedding_source, crop, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 'server', ?9, ?10)",
            params![
                f.id, cid, pid, blob(&f.embedding), f.bbox.to_string(), f.landmarks.to_string(),
                f.detection_score, f.quality.to_string(), f.crop, t
            ],
        )?;
        out.push(FaceRow {
            rowid: tx.last_insert_rowid(),
            id: f.id.clone(),
            person_id: pid.to_owned(),
            bbox: f.bbox.clone(),
            landmarks: f.landmarks.clone(),
            detection_score: f.detection_score,
            quality: f.quality.clone(),
            embedding_source: "server".into(),
            has_crop: f.crop.is_some(),
            created_at: t.clone(),
        });
    }
    Ok(out)
}

impl CollectionRow {
    pub fn json(&self) -> Value {
        json!({
            "id": self.id, "name": self.name, "description": self.description,
            "default_threshold": self.default_threshold, "metadata": self.metadata,
            "detection": {
                "threshold": self.det_threshold, "nms_threshold": self.det_nms,
                "single_face_selection": self.det_selection, "input_sizes": [[640, 640]],
            },
            "detection_revision": self.detection_revision,
            "search_profile": self.search_profile, "search_revision": self.search_revision,
            "save_face_crops": self.save_face_crops, "max_faces_per_person": self.max_faces_per_person,
            "capacity_rows": self.capacity_rows, "load_policy": self.load_policy,
            "model_id": self.model_id, "model_digest": self.model_digest,
            "embedding_dimension": paddock_engine::gpu_model::face::EMBED,
            "preprocessing_version": super::preprocessing(),
            "embedding_contract_id": self.embedding_contract_id,
            "person_count": self.person_count, "face_count": self.face_count,
            "created_at": self.created_at, "updated_at": self.updated_at,
        })
    }
}

impl PersonRow {
    pub fn json(&self) -> Value {
        json!({
            "id": self.id, "name": self.name, "external_id": self.external_id, "metadata": self.metadata,
            "face_count": self.face_count, "created_at": self.created_at, "updated_at": self.updated_at,
        })
    }
}

impl FaceRow {
    pub fn json(&self, c: &CollectionRow) -> Value {
        json!({
            "id": self.id, "person_id": self.person_id, "bounding_box": self.bbox,
            "landmarks": self.landmarks, "detection_score": self.detection_score, "quality": self.quality,
            "model_id": c.model_id, "model_digest": c.model_digest,
            "preprocessing_version": super::preprocessing(), "embedding_source": self.embedding_source,
            "embedding_contract_id": c.embedding_contract_id, "has_crop": self.has_crop,
            "created_at": self.created_at,
        })
    }
}

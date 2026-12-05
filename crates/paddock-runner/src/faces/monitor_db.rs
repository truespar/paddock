//! The monitors' stored configuration, beside the gallery in its SQLite file
//! (a monitor names the collection it searches, which then cannot be deleted
//! under it). The camera URL is stored sealed (see `seal`).

use rusqlite::{OptionalExtension, params};

use super::gallery::{Gallery, GalleryError, now};

#[derive(Clone, Debug, PartialEq)]
pub struct MonitorRow {
    pub id: String,
    pub name: String,
    pub description: String,
    pub enabled: bool,
    /// the camera URL, sealed
    pub url_sealed: String,
    pub collection_id: String,
    pub inference_fps: f64,
    pub match_threshold: Option<f64>,
    pub event_buffer_size: i64,
    pub confirm_frames: i64,
    pub absence_timeout: f64,
    pub cooldown: f64,
    pub emit_unknown: bool,
    pub preview_enabled: bool,
    pub created_at: String,
    pub updated_at: String,
}

const COLS: &str = "id, name, description, enabled, source_url_ciphertext, collection_id, inference_fps, \
    match_threshold, event_buffer_size, confirm_frames, absence_timeout_seconds, cooldown_seconds, emit_unknown, \
    preview_enabled, created_at, updated_at";

fn row(r: &rusqlite::Row<'_>) -> rusqlite::Result<MonitorRow> {
    Ok(MonitorRow {
        id: r.get(0)?,
        name: r.get(1)?,
        description: r.get(2)?,
        enabled: r.get::<_, i64>(3)? != 0,
        url_sealed: r.get(4)?,
        collection_id: r.get(5)?,
        inference_fps: r.get(6)?,
        match_threshold: r.get(7)?,
        event_buffer_size: r.get(8)?,
        confirm_frames: r.get(9)?,
        absence_timeout: r.get(10)?,
        cooldown: r.get(11)?,
        emit_unknown: r.get::<_, i64>(12)? != 0,
        preview_enabled: r.get::<_, i64>(13)? != 0,
        created_at: r.get(14)?,
        updated_at: r.get(15)?,
    })
}

impl Gallery {
    pub fn create_monitor(&self, m: &MonitorRow) -> Result<MonitorRow, GalleryError> {
        let t = now();
        let n = self.db().execute(
            &format!("INSERT OR IGNORE INTO monitors ({COLS}) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?15)"),
            params![
                m.id, m.name, m.description, m.enabled as i64, m.url_sealed, m.collection_id, m.inference_fps,
                m.match_threshold, m.event_buffer_size, m.confirm_frames, m.absence_timeout, m.cooldown,
                m.emit_unknown as i64, m.preview_enabled as i64, t
            ],
        )?;
        if n == 0 {
            return Err(GalleryError::Conflict(
                "monitor_exists",
                "The Monitor already exists.".into(),
            ));
        }
        self.monitor(&m.id)?
            .ok_or_else(|| GalleryError::Db("lost the new monitor".into()))
    }

    pub fn monitor(&self, id: &str) -> Result<Option<MonitorRow>, GalleryError> {
        Ok(self
            .db()
            .query_row(
                &format!("SELECT {COLS} FROM monitors WHERE id = ?1"),
                [id],
                row,
            )
            .optional()?)
    }

    pub fn monitors(
        &self,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MonitorRow>, GalleryError> {
        let db = self.db();
        let mut st = db.prepare(&format!(
            "SELECT {COLS} FROM monitors WHERE id > ?1 ORDER BY id LIMIT ?2"
        ))?;
        let rows = st.query_map(params![after.unwrap_or(""), limit as i64], row)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    pub fn enabled_monitors(&self) -> Result<Vec<MonitorRow>, GalleryError> {
        let db = self.db();
        let mut st = db.prepare(&format!(
            "SELECT {COLS} FROM monitors WHERE enabled = 1 ORDER BY id"
        ))?;
        let rows = st.query_map([], row)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Store the merged settings.
    pub fn update_monitor(&self, m: &MonitorRow) -> Result<MonitorRow, GalleryError> {
        let n = self.db().execute(
            "UPDATE monitors SET name = ?2, description = ?3, enabled = ?4, source_url_ciphertext = ?5,
               collection_id = ?6, inference_fps = ?7, match_threshold = ?8, event_buffer_size = ?9,
               confirm_frames = ?10, absence_timeout_seconds = ?11, cooldown_seconds = ?12, emit_unknown = ?13,
               preview_enabled = ?14, updated_at = ?15 WHERE id = ?1",
            params![
                m.id, m.name, m.description, m.enabled as i64, m.url_sealed, m.collection_id, m.inference_fps,
                m.match_threshold, m.event_buffer_size, m.confirm_frames, m.absence_timeout, m.cooldown,
                m.emit_unknown as i64, m.preview_enabled as i64, now()
            ],
        )?;
        if n == 0 {
            return Err(GalleryError::NotFound("monitor", m.id.clone()));
        }
        self.monitor(&m.id)?
            .ok_or_else(|| GalleryError::NotFound("monitor", m.id.clone()))
    }

    pub fn delete_monitor(&self, id: &str) -> Result<bool, GalleryError> {
        Ok(self
            .db()
            .execute("DELETE FROM monitors WHERE id = ?1", [id])?
            > 0)
    }

    /// How many monitors search `cid`.
    pub fn monitors_using(&self, cid: &str) -> Result<i64, GalleryError> {
        Ok(self.db().query_row(
            "SELECT COUNT(*) FROM monitors WHERE collection_id = ?1",
            [cid],
            |r| r.get(0),
        )?)
    }
}

//! The MRZ read: a document's machine readable zone from a photograph of its
//! photo page (`POST /v1/mrz`), on the faces runner beside the faces API - an
//! add-on of the faces bundle (`mrz`: PP-OCRv6 medium's text detector and
//! recognizer). The zone is personal data - no image, line or field is ever
//! logged.

pub(crate) mod api;
pub(crate) mod ctc;
pub(crate) mod parse;
pub(crate) mod read;
pub(crate) mod zone;

use serde::Deserialize;

use super::Component;

/// The bundle's MRZ section: the text detector (`kind`
/// "ppocrv6-medium-det") and recognizer ("ppocrv6-medium-rec").
#[derive(Debug, Clone, Deserialize)]
pub struct MrzComponent {
    pub detector: Component,
    pub recognizer: Component,
    #[serde(default)]
    pub license: Option<String>,
}

impl MrzComponent {
    pub(crate) fn check(&self) -> Result<(), String> {
        if self.detector.kind != "ppocrv6-medium-det" {
            return Err(format!(
                "faces mrz detector kind {:?} is not served",
                self.detector.kind
            ));
        }
        if self.recognizer.kind != "ppocrv6-medium-rec" {
            return Err(format!(
                "faces mrz recognizer kind {:?} is not served",
                self.recognizer.kind
            ));
        }
        Ok(())
    }
}

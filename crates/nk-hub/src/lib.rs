//! Async Model Hub: Ollama OCI Registry + Hugging Face Hub + Content-Addressed Store + SQLite WAL Catalog.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use nk_core::{NkError, Result};
use reqwest::Client;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRecord {
    pub name: String,
    pub source: String,
    pub blob_path: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub created_at: String,
}

impl ModelRecord {
    /// Returns true when this model is zero-copy linked from an external cache (e.g. llama.cpp,
    /// Ollama, Hugging Face, LM Studio, or a local directory) and must never be deleted on `remove()`.
    pub fn is_external(&self) -> bool {
        self.source.starts_with("external:")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanRootInfo {
    pub source: String,
    pub path: String,
    pub exists: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScannedModel {
    pub name: String,
    pub source_kind: String,
    pub path: String,
    pub size_bytes: u64,
    pub shard_count: usize,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanReport {
    pub searched_roots: Vec<ScanRootInfo>,
    pub found: Vec<ScannedModel>,
    pub newly_registered: usize,
    pub already_registered: usize,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PullProgress {
    pub phase: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoverModel {
    pub id: String,
    pub source: String,
    pub category: String,
    pub name: String,
    pub description: String,
    pub params: String,
    pub downloads: i64,
    pub likes: i64,
    pub updated_at: String,
    pub installed: bool,
}

#[derive(Debug, Clone)]
pub struct ModelHub {
    pub data_dir: PathBuf,
    client: Client,
}

#[derive(Debug, Deserialize)]
struct OciManifest {
    layers: Vec<OciLayer>,
}

#[derive(Debug, Deserialize)]
struct OciLayer {
    #[serde(rename = "mediaType")]
    media_type: String,
    digest: String,
    #[serde(default)]
    size: u64,
}

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(rename = "type")]
    entry_type: String,
}

#[derive(Debug, Deserialize)]
struct HfModelApiItem {
    id: String,
    #[serde(default)]
    downloads: i64,
    #[serde(default)]
    likes: i64,
    #[serde(default, rename = "lastModified")]
    last_modified: String,
    #[serde(default)]
    tags: Vec<String>,
}

impl ModelHub {
    pub fn open<P: AsRef<Path>>(data_dir: P) -> Result<Self> {
        let data_dir = data_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(data_dir.join("blobs"))?;
        let conn = Self::open_db(&data_dir)?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE IF NOT EXISTS models (
                 name TEXT PRIMARY KEY,
                 source TEXT NOT NULL,
                 blob_path TEXT NOT NULL,
                 sha256 TEXT NOT NULL,
                 size_bytes INTEGER NOT NULL,
                 created_at TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS discover_models (
                 id TEXT PRIMARY KEY,
                 source TEXT NOT NULL,
                 category TEXT NOT NULL,
                 name TEXT NOT NULL,
                 description TEXT NOT NULL,
                 params TEXT NOT NULL,
                 downloads INTEGER NOT NULL DEFAULT 0,
                 likes INTEGER NOT NULL DEFAULT 0,
                 updated_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_discover_src_cat ON discover_models(source, category);",
        )
        .map_err(|e| NkError::Hub(format!("sqlite init: {e}")))?;

        let client = Client::builder()
            .user_agent("NulKast-LLM/0.1")
            .build()
            .map_err(|e| NkError::Hub(format!("http client: {e}")))?;

        Ok(Self { data_dir, client })
    }

    fn open_db(data_dir: &Path) -> Result<Connection> {
        Connection::open(data_dir.join("catalog.db"))
            .map_err(|e| NkError::Hub(format!("sqlite open: {e}")))
    }

    pub fn list(&self) -> Result<Vec<ModelRecord>> {
        let conn = Self::open_db(&self.data_dir)?;
        let mut stmt = conn
            .prepare("SELECT name, source, blob_path, sha256, size_bytes, created_at FROM models ORDER BY name")
            .map_err(|e| NkError::Hub(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(ModelRecord {
                    name: r.get(0)?,
                    source: r.get(1)?,
                    blob_path: r.get(2)?,
                    sha256: r.get(3)?,
                    size_bytes: r.get::<_, i64>(4)? as u64,
                    created_at: r.get(5)?,
                })
            })
            .map_err(|e| NkError::Hub(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| NkError::Hub(e.to_string()))?);
        }
        Ok(out)
    }

    pub fn resolve(&self, name: &str) -> Result<PathBuf> {
        let direct = Path::new(name);
        if direct.exists() && direct.is_file() {
            return Ok(direct.to_path_buf());
        }
        let conn = Self::open_db(&self.data_dir)?;
        let path: String = conn
            .query_row("SELECT blob_path FROM models WHERE name = ?1", params![name], |r| r.get(0))
            .map_err(|_| NkError::Missing(format!("model '{name}' not found in catalog")))?;
        let p = PathBuf::from(path);
        if !p.exists() {
            return Err(NkError::Missing(format!(
                "blob for '{name}' missing at {}",
                p.display()
            )));
        }
        Ok(p)
    }

    /// Remove model from catalog and delete its blob file ONLY if it is managed inside
    /// `<data_dir>/blobs` (never deletes zero-copy linked external models such as llama.cpp caches).
    pub fn remove(&self, name: &str) -> Result<u64> {
        let conn = Self::open_db(&self.data_dir)?;
        let (source, blob_path, size_bytes): (String, String, i64) = conn
            .query_row(
                "SELECT source, blob_path, size_bytes FROM models WHERE name = ?1",
                params![name],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .map_err(|_| NkError::Missing(format!("model '{name}' not in catalog")))?;
        conn.execute("DELETE FROM models WHERE name = ?1", params![name])
            .map_err(|e| NkError::Hub(e.to_string()))?;

        // Never delete files belonging to external caches (llama.cpp, Ollama, HF, LM Studio, local).
        let is_managed = !source.starts_with("external:") && is_path_under_blobs(&self.data_dir, Path::new(&blob_path));
        if !is_managed {
            return Ok(0);
        }

        let remaining: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM models WHERE blob_path = ?1",
                params![&blob_path],
                |r| r.get(0),
            )
            .unwrap_or(0);
        if remaining == 0 {
            let p = Path::new(&blob_path);
            if p.exists() {
                let _ = std::fs::remove_file(p);
            }
            // If this was a multi-shard GGUF (`*-00001-of-NNNNN.gguf`), clean up all sibling shards.
            if let Some(fname) = p.file_name().and_then(|s| s.to_str())
                && let Some(split) = parse_split_gguf(fname)
                && let Some(parent) = p.parent()
            {
                for shard_idx in 1..=split.count {
                    let sp = parent.join(split.local_shard_name(shard_idx));
                    if sp.exists() {
                        let _ = std::fs::remove_file(&sp);
                    }
                    let part = sp.with_extension("gguf.part");
                    if part.exists() {
                        let _ = std::fs::remove_file(&part);
                    }
                }
                // Remove the dedicated split directory if now empty (never removes `blobs/` itself).
                if parent.file_name().and_then(|s| s.to_str()) != Some("blobs") {
                    let _ = std::fs::remove_dir(parent);
                }
            }
        }
        Ok(size_bytes as u64)
    }

    fn upsert(&self, rec: &ModelRecord) -> Result<()> {
        let conn = Self::open_db(&self.data_dir)?;
        conn.execute(
            "INSERT OR REPLACE INTO models (name, source, blob_path, sha256, size_bytes, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                rec.name,
                rec.source,
                rec.blob_path,
                rec.sha256,
                rec.size_bytes as i64,
                rec.created_at
            ],
        )
        .map_err(|e| NkError::Hub(e.to_string()))?;
        Ok(())
    }

    /// Pull a model from `ollama:<name[:tag]>` or `hf:<org/repo[:file.gguf]>`.
    pub async fn pull(&self, spec: &str) -> Result<ModelRecord> {
        self.pull_with_progress(spec, |_| {}).await
    }

    /// Pull a model while emitting throttled `PullProgress` updates.
    pub async fn pull_with_progress<F>(&self, spec: &str, mut on_progress: F) -> Result<ModelRecord>
    where
        F: FnMut(PullProgress) + Send,
    {
        if let Some(rest) = spec.strip_prefix("ollama:") {
            self.pull_ollama(spec, rest, &mut on_progress).await
        } else if let Some(rest) = spec.strip_prefix("hf:") {
            self.pull_huggingface(spec, rest, &mut on_progress).await
        } else {
            self.pull_ollama(spec, spec, &mut on_progress).await
        }
    }

    async fn pull_ollama<F>(
        &self,
        full_name: &str,
        ref_str: &str,
        on_progress: &mut F,
    ) -> Result<ModelRecord>
    where
        F: FnMut(PullProgress) + Send,
    {
        on_progress(PullProgress {
            phase: "Fetching Ollama manifest".into(),
            downloaded_bytes: 0,
            total_bytes: None,
        });
        let (repo_part, tag) = ref_str.split_once(':').unwrap_or((ref_str, "latest"));
        let full_repo = if repo_part.contains('/') {
            repo_part.to_owned()
        } else {
            format!("library/{repo_part}")
        };

        let manifest_url = format!("https://registry.ollama.ai/v2/{full_repo}/manifests/{tag}");
        let resp = self
            .client
            .get(&manifest_url)
            .header("Accept", "application/vnd.docker.distribution.manifest.v2+json")
            .send()
            .await
            .map_err(|e| NkError::Hub(format!("ollama manifest request: {e}")))?;

        if !resp.status().is_success() {
            return Err(NkError::Hub(format!(
                "ollama manifest HTTP {} for {manifest_url}",
                resp.status()
            )));
        }
        let manifest: OciManifest = resp
            .json()
            .await
            .map_err(|e| NkError::Hub(format!("ollama manifest JSON: {e}")))?;

        let model_layer = manifest
            .layers
            .iter()
            .find(|l| l.media_type == "application/vnd.ollama.image.model")
            .ok_or_else(|| NkError::Hub("no GGUF model layer in Ollama manifest".into()))?;

        let expected_hex = model_layer
            .digest
            .strip_prefix("sha256:")
            .unwrap_or(&model_layer.digest);
        let blob_url = format!(
            "https://registry.ollama.ai/v2/{full_repo}/blobs/{}",
            model_layer.digest
        );
        let (blob_path, sha256, size_bytes) = self
            .download_blob(&blob_url, Some(expected_hex), None, model_layer.size, on_progress)
            .await?;

        let rec = ModelRecord {
            name: full_name.to_owned(),
            source: "ollama".to_owned(),
            blob_path: blob_path.to_string_lossy().into_owned(),
            sha256,
            size_bytes,
            created_at: unix_now_string(),
        };
        self.upsert(&rec)?;
        Ok(rec)
    }

    async fn pull_huggingface<F>(
        &self,
        full_name: &str,
        ref_str: &str,
        on_progress: &mut F,
    ) -> Result<ModelRecord>
    where
        F: FnMut(PullProgress) + Send,
    {
        let (repo, explicit_file) = match ref_str.split_once(':') {
            Some((r, f)) => (r, Some(f.to_owned())),
            None => (ref_str, None),
        };
        let token = std::env::var("HF_TOKEN").ok();

        let (filename, tree_sizes) = match explicit_file {
            Some(f) => {
                let sizes = if parse_split_gguf(&f).is_some() {
                    self.fetch_hf_tree_sizes(repo, token.as_deref()).await.unwrap_or_default()
                } else {
                    std::collections::HashMap::new()
                };
                (f, sizes)
            }
            None => {
                on_progress(PullProgress {
                    phase: "Discovering best GGUF quantization".into(),
                    downloaded_bytes: 0,
                    total_bytes: None,
                });
                self.discover_hf_gguf(repo, token.as_deref()).await?
            }
        };

        if let Some(split) = parse_split_gguf(&filename) {
            return self
                .pull_huggingface_split(full_name, repo, &split, &tree_sizes, token.as_deref(), on_progress)
                .await;
        }

        let url = format!("https://huggingface.co/{repo}/resolve/main/{filename}");
        let (blob_path, sha256, size_bytes) = self
            .download_blob(&url, None, token.as_deref(), 0, on_progress)
            .await?;

        let rec = ModelRecord {
            name: full_name.to_owned(),
            source: format!("huggingface:{repo}/{filename}"),
            blob_path: blob_path.to_string_lossy().into_owned(),
            sha256,
            size_bytes,
            created_at: unix_now_string(),
        };
        self.upsert(&rec)?;
        Ok(rec)
    }

    async fn pull_huggingface_split<F>(
        &self,
        full_name: &str,
        repo: &str,
        split: &SplitGgufSpec,
        tree_sizes: &std::collections::HashMap<String, u64>,
        token: Option<&str>,
        on_progress: &mut F,
    ) -> Result<ModelRecord>
    where
        F: FnMut(PullProgress) + Send,
    {
        let split_key = sanitize_split_dir_name(&format!("{repo}__{}", split.file_prefix));
        let split_dir = self.data_dir.join("blobs").join("splits").join(split_key);
        std::fs::create_dir_all(&split_dir)?;

        let shard_remote_paths: Vec<String> = (1..=split.count)
            .map(|i| split.remote_shard_path(i))
            .collect();
        let known_total: Option<u64> = {
            let mut sum = 0u64;
            let mut all_known = true;
            for rp in &shard_remote_paths {
                if let Some(&sz) = tree_sizes.get(rp)
                    && sz > 0
                {
                    sum += sz;
                } else {
                    all_known = false;
                }
            }
            if all_known && sum > 0 { Some(sum) } else { None }
        };

        let mut aggregate_done: u64 = 0;
        let mut combined_hasher = Sha256::new();
        let mut first_shard_path = PathBuf::new();

        for (idx0, shard_remote) in shard_remote_paths.iter().enumerate() {
            let shard_num = idx0 + 1;
            let dest_path = split_dir.join(split.local_shard_name(shard_num));
            if shard_num == 1 {
                first_shard_path = dest_path.clone();
            }
            let expected_sz = tree_sizes.get(shard_remote).copied().unwrap_or(0);
            let url = format!("https://huggingface.co/{repo}/resolve/main/{shard_remote}");
            let phase = format!("Downloading shard {shard_num}/{}", split.count);

            let (shard_sha, shard_sz) = self
                .download_shard_to_path(
                    &url,
                    &dest_path,
                    token,
                    expected_sz,
                    &phase,
                    aggregate_done,
                    known_total,
                    on_progress,
                )
                .await?;
            combined_hasher.update(shard_sha.as_bytes());
            aggregate_done += shard_sz;
        }

        let combined_sha = format!("{:x}", combined_hasher.finalize());
        on_progress(PullProgress {
            phase: "Complete".into(),
            downloaded_bytes: aggregate_done,
            total_bytes: Some(aggregate_done),
        });

        let rec = ModelRecord {
            name: full_name.to_owned(),
            source: format!(
                "huggingface:{repo}/{} ({} shards)",
                split.remote_shard_path(1),
                split.count
            ),
            blob_path: first_shard_path.to_string_lossy().into_owned(),
            sha256: combined_sha,
            size_bytes: aggregate_done,
            created_at: unix_now_string(),
        };
        self.upsert(&rec)?;
        Ok(rec)
    }

    #[allow(clippy::too_many_arguments)]
    async fn download_shard_to_path<F>(
        &self,
        url: &str,
        dest_path: &Path,
        bearer_token: Option<&str>,
        expected_size: u64,
        phase: &str,
        base_downloaded: u64,
        aggregate_total: Option<u64>,
        on_progress: &mut F,
    ) -> Result<(String, u64)>
    where
        F: FnMut(PullProgress) + Send,
    {
        // Fast path: shard already downloaded with exact expected size (resumes interrupted multi-shard pulls).
        if expected_size > 0
            && dest_path.exists()
            && let Ok(meta) = std::fs::metadata(dest_path)
            && meta.len() == expected_size
        {
            on_progress(PullProgress {
                phase: format!("{phase} (cached)"),
                downloaded_bytes: base_downloaded + expected_size,
                total_bytes: aggregate_total.or(Some(base_downloaded + expected_size)),
            });
            let digest_hex = format!("cached-{expected_size}-{}", dest_path.file_name().and_then(|s| s.to_str()).unwrap_or("shard"));
            return Ok((digest_hex, expected_size));
        }

        let mut req = self.client.get(url);
        if let Some(t) = bearer_token {
            req = req.bearer_auth(t);
        }
        let mut resp = req
            .send()
            .await
            .map_err(|e| NkError::Hub(format!("shard download request failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(NkError::Hub(format!(
                "shard download HTTP {} for {url}",
                resp.status()
            )));
        }

        let shard_total = resp
            .content_length()
            .or_else(|| (expected_size > 0).then_some(expected_size));
        let reported_total = aggregate_total.or_else(|| shard_total.map(|s| base_downloaded + s));
        on_progress(PullProgress {
            phase: phase.to_owned(),
            downloaded_bytes: base_downloaded,
            total_bytes: reported_total,
        });

        let tmp_path = dest_path.with_extension("gguf.part");
        let mut file = tokio::fs::File::create(&tmp_path).await?;
        let mut hasher = Sha256::new();
        let mut written: u64 = 0;
        let mut last_emit = Instant::now();

        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| NkError::Hub(format!("shard stream read: {e}")))?
        {
            file.write_all(&chunk).await?;
            hasher.update(&chunk);
            written += chunk.len() as u64;
            if last_emit.elapsed() >= Duration::from_millis(120) {
                on_progress(PullProgress {
                    phase: phase.to_owned(),
                    downloaded_bytes: base_downloaded + written,
                    total_bytes: reported_total,
                });
                last_emit = Instant::now();
            }
        }
        file.flush().await?;
        drop(file);

        let digest_hex = format!("{:x}", hasher.finalize());
        tokio::fs::rename(&tmp_path, dest_path).await?;
        Ok((digest_hex, written))
    }

    async fn fetch_hf_tree_entries(&self, repo: &str, token: Option<&str>) -> Result<Vec<HfTreeEntry>> {
        let url = format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=true");
        let mut req = self.client.get(&url);
        if let Some(t) = token {
            req = req.bearer_auth(t);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| NkError::Hub(format!("hf tree request: {e}")))?;
        if !resp.status().is_success() {
            return Err(NkError::Hub(format!(
                "hf tree HTTP {} for {url}",
                resp.status()
            )));
        }
        resp.json()
            .await
            .map_err(|e| NkError::Hub(format!("hf tree JSON: {e}")))
    }

    async fn fetch_hf_tree_sizes(
        &self,
        repo: &str,
        token: Option<&str>,
    ) -> Result<std::collections::HashMap<String, u64>> {
        let entries = self.fetch_hf_tree_entries(repo, token).await?;
        Ok(entries
            .into_iter()
            .filter(|e| e.entry_type == "file")
            .map(|e| (e.path, e.size))
            .collect())
    }

    async fn discover_hf_gguf(
        &self,
        repo: &str,
        token: Option<&str>,
    ) -> Result<(String, std::collections::HashMap<String, u64>)> {
        let entries = self.fetch_hf_tree_entries(repo, token).await?;
        let sizes: std::collections::HashMap<String, u64> = entries
            .iter()
            .filter(|e| e.entry_type == "file")
            .map(|e| (e.path.clone(), e.size))
            .collect();
        let chosen = select_best_hf_gguf(&entries)
            .ok_or_else(|| NkError::Hub(format!("no .gguf files found in HF repo {repo}")))?;
        Ok((chosen, sizes))
    }

    async fn download_blob<F>(
        &self,
        url: &str,
        expected_sha256: Option<&str>,
        bearer_token: Option<&str>,
        expected_size: u64,
        on_progress: &mut F,
    ) -> Result<(PathBuf, String, u64)>
    where
        F: FnMut(PullProgress) + Send,
    {
        // Fast path: content-addressed blob already exists
        if let Some(hex) = expected_sha256 {
            let final_path = self.data_dir.join("blobs").join(format!("sha256-{hex}.gguf"));
            if final_path.exists() {
                let sz = std::fs::metadata(&final_path)?.len();
                on_progress(PullProgress {
                    phase: "Cached (already verified)".into(),
                    downloaded_bytes: sz,
                    total_bytes: Some(sz),
                });
                return Ok((final_path, hex.to_owned(), sz));
            }
        }

        let mut req = self.client.get(url);
        if let Some(t) = bearer_token {
            req = req.bearer_auth(t);
        }
        let mut resp = req
            .send()
            .await
            .map_err(|e| NkError::Hub(format!("download request failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(NkError::Hub(format!(
                "download HTTP {} for {url}",
                resp.status()
            )));
        }

        let total_bytes = resp
            .content_length()
            .or_else(|| (expected_size > 0).then_some(expected_size));
        on_progress(PullProgress {
            phase: "Downloading".into(),
            downloaded_bytes: 0,
            total_bytes,
        });

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!("tmp-{}-{seq}.part", unix_now_string());
        let tmp_path = self.data_dir.join("blobs").join(tmp_name);
        let mut file = tokio::fs::File::create(&tmp_path).await?;
        let mut hasher = Sha256::new();
        let mut written: u64 = 0;
        let mut last_emit = Instant::now();

        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| NkError::Hub(format!("stream read: {e}")))?
        {
            file.write_all(&chunk).await?;
            hasher.update(&chunk);
            written += chunk.len() as u64;
            if last_emit.elapsed() >= Duration::from_millis(120) {
                on_progress(PullProgress {
                    phase: "Downloading".into(),
                    downloaded_bytes: written,
                    total_bytes,
                });
                last_emit = Instant::now();
            }
        }
        file.flush().await?;
        drop(file);

        on_progress(PullProgress {
            phase: "Verifying SHA-256".into(),
            downloaded_bytes: written,
            total_bytes: total_bytes.or(Some(written)),
        });

        let digest_hex = format!("{:x}", hasher.finalize());
        if let Some(exp) = expected_sha256
            && digest_hex != exp
        {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return Err(NkError::Hub(format!(
                "SHA-256 mismatch: expected {exp}, got {digest_hex}"
            )));
        }

        let final_path = self
            .data_dir
            .join("blobs")
            .join(format!("sha256-{digest_hex}.gguf"));
        tokio::fs::rename(&tmp_path, &final_path).await?;
        on_progress(PullProgress {
            phase: "Complete".into(),
            downloaded_bytes: written,
            total_bytes: Some(written),
        });
        Ok((final_path, digest_hex, written))
    }

    /// Query the cached discovery catalog from SQLite WAL, annotated with `installed` status.
    pub fn list_discover(&self, source: Option<&str>, category: Option<&str>) -> Result<Vec<DiscoverModel>> {
        let conn = Self::open_db(&self.data_dir)?;
        let installed_names: std::collections::HashSet<String> = self
            .list()?
            .into_iter()
            .map(|m| m.name)
            .collect();

        let mut stmt = conn
            .prepare(
                "SELECT id, source, category, name, description, params, downloads, likes, updated_at
                 FROM discover_models
                 WHERE (?1 IS NULL OR source = ?1)
                   AND (?2 IS NULL OR category = ?2)
                 ORDER BY updated_at DESC, downloads DESC",
            )
            .map_err(|e| NkError::Hub(e.to_string()))?;

        let rows = stmt
            .query_map(params![source, category], |r| {
                let id: String = r.get(0)?;
                Ok(DiscoverModel {
                    installed: installed_names.contains(&id),
                    id,
                    source: r.get(1)?,
                    category: r.get(2)?,
                    name: r.get(3)?,
                    description: r.get(4)?,
                    params: r.get(5)?,
                    downloads: r.get(6)?,
                    likes: r.get(7)?,
                    updated_at: r.get(8)?,
                })
            })
            .map_err(|e| NkError::Hub(e.to_string()))?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| NkError::Hub(e.to_string()))?);
        }
        Ok(out)
    }

    /// Sync latest models from Hugging Face Hub (live API) + curated Ollama & llama.cpp catalogs into SQLite WAL.
    pub async fn sync_discover_catalog(&self) -> Result<usize> {
        let mut records: Vec<DiscoverModel> = Vec::new();
        let now = unix_now_string();

        // 1. Live Hugging Face Hub: latest GGUF models + top downloaded GGUFs
        let hf_urls = [
            "https://huggingface.co/api/models?filter=gguf&sort=lastModified&direction=-1&limit=30",
            "https://huggingface.co/api/models?filter=gguf&sort=downloads&direction=-1&limit=25",
        ];
        for url in hf_urls {
            if let Ok(resp) = self.client.get(url).send().await
                && resp.status().is_success()
                && let Ok(items) = resp.json::<Vec<HfModelApiItem>>().await
            {
                for item in items {
                    let lower = item.id.to_lowercase();
                    let is_llamacpp = lower.starts_with("bartowski/")
                        || lower.starts_with("unsloth/")
                        || lower.starts_with("ggml-org/")
                        || lower.starts_with("lmstudio-community/");
                    let source = if is_llamacpp { "llama.cpp" } else { "huggingface" };
                    let category = classify_model_category(&item.id, &item.tags);
                    let params = extract_param_size(&item.id);
                    let short_name = item.id.split('/').next_back().unwrap_or(&item.id).to_owned();
                    let desc = format!("GGUF repo {} ({} downloads)", item.id, item.downloads);
                    records.push(DiscoverModel {
                        id: format!("hf:{}", item.id),
                        source: source.to_owned(),
                        category: category.to_owned(),
                        name: short_name,
                        description: desc,
                        params,
                        downloads: item.downloads,
                        likes: item.likes,
                        updated_at: if item.last_modified.is_empty() { now.clone() } else { item.last_modified },
                        installed: false,
                    });
                }
            }
        }

        // 2. Latest Ollama Registry models across all categories
        let ollama_seed: &[(&str, &str, &str, &str, &str)] = &[
            ("ollama:smollm2:135m", "Small / Edge", "SmolLM2 135M", "Ultra-fast 135M instruct model (~258 MiB, great for instant CPU testing)", "135M"),
            ("ollama:qwen2.5:0.5b", "Small / Edge", "Qwen 2.5 0.5B", "Compact multilingual instruct model by Alibaba Qwen", "0.5B"),
            ("ollama:llama3.2:1b", "Small / Edge", "Llama 3.2 1B", "Meta's lightweight edge chat model", "1B"),
            ("ollama:llama3.2:3b", "Chat / General", "Llama 3.2 3B", "Fast general-purpose instruction model by Meta", "3B"),
            ("ollama:gemma3:4b", "Chat / General", "Gemma 3 4B", "Google's latest 4B open model with strong reasoning", "4B"),
            ("ollama:mistral:7b", "Chat / General", "Mistral 7B", "High-throughput 7B general instruct model", "7B"),
            ("ollama:qwen2.5-coder:1.5b", "Coding", "Qwen 2.5 Coder 1.5B", "Fast local code completion & editing model", "1.5B"),
            ("ollama:qwen2.5-coder:7b", "Coding", "Qwen 2.5 Coder 7B", "Top-tier 7B code generation & refactoring model", "7B"),
            ("ollama:deepseek-r1:1.5b", "Reasoning", "DeepSeek-R1 1.5B", "Distilled chain-of-thought reasoning model", "1.5B"),
            ("ollama:deepseek-r1:7b", "Reasoning", "DeepSeek-R1 7B", "Strong 7B chain-of-thought reasoning model", "7B"),
            ("ollama:phi4-mini", "Reasoning", "Phi-4 Mini", "Microsoft's compact high-reasoning STEM model", "3.8B"),
            ("ollama:llava:7b", "Vision / Multimodal", "LLaVA 7B", "Multimodal vision-language assistant", "7B"),
            ("ollama:nomic-embed-text", "Embeddings", "Nomic Embed Text", "High-accuracy local text embedding model for RAG", "137M"),
        ];
        for (id, cat, name, desc, params) in ollama_seed {
            records.push(DiscoverModel {
                id: (*id).to_owned(),
                source: "ollama".to_owned(),
                category: (*cat).to_owned(),
                name: (*name).to_owned(),
                description: (*desc).to_owned(),
                params: (*params).to_owned(),
                downloads: 0,
                likes: 0,
                updated_at: now.clone(),
                installed: false,
            });
        }

        // Persist atomically into SQLite WAL
        let mut conn = Self::open_db(&self.data_dir)?;
        let tx = conn.transaction().map_err(|e| NkError::Hub(e.to_string()))?;
        for r in &records {
            tx.execute(
                "INSERT OR REPLACE INTO discover_models
                 (id, source, category, name, description, params, downloads, likes, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    r.id,
                    r.source,
                    r.category,
                    r.name,
                    r.description,
                    r.params,
                    r.downloads,
                    r.likes,
                    r.updated_at
                ],
            )
            .map_err(|e| NkError::Hub(e.to_string()))?;
        }
        tx.commit().map_err(|e| NkError::Hub(e.to_string()))?;
        Ok(records.len())
    }

    /// Scan well-known external GGUF caches (`llama.cpp`, Hugging Face, Ollama, LM Studio,
    /// `$LLAMA_CACHE`, `$NULKAST_EXTERNAL_DIRS`, `/data/external`, WSL2 Windows AppData, plus
    /// `extra_roots` and any untracked folders inside `self.data_dir`) and optionally zero-copy
    /// register newly found models into `catalog.db`.
    pub fn scan_external(&self, extra_roots: &[PathBuf], register: bool) -> Result<ScanReport> {
        let mut roots = build_scan_roots(extra_roots, true);
        // Also scan untracked subdirectories inside `self.data_dir` (excluding managed `blobs/`).
        if let Ok(entries) = std::fs::read_dir(&self.data_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() && p.file_name().and_then(|s| s.to_str()) != Some("blobs") {
                    push_unique_root(&mut roots, "local".to_owned(), p);
                }
            }
        }

        let existing = self.list()?;
        let mut by_canon: std::collections::HashMap<PathBuf, String> = std::collections::HashMap::new();
        let mut used_names: std::collections::HashSet<String> = std::collections::HashSet::new();
        for rec in &existing {
            used_names.insert(rec.name.clone());
            let p = PathBuf::from(&rec.blob_path);
            let key = std::fs::canonicalize(&p).unwrap_or(p);
            by_canon.insert(key, rec.name.clone());
        }

        let mut report = scan_roots_internal(&roots);
        for item in &mut report.found {
            let p = PathBuf::from(&item.path);
            let canon = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
            if let Some(existing_name) = by_canon.get(&canon) {
                item.name = existing_name.clone();
                item.status = "already_registered".to_owned();
                report.already_registered += 1;
                continue;
            }
            if !register {
                item.status = "discovered".to_owned();
                continue;
            }

            let mut final_name = item.name.clone();
            if used_names.contains(&final_name) {
                let mut suffix = 2usize;
                loop {
                    let candidate = format!("{}-{suffix}", item.name);
                    if !used_names.contains(&candidate) {
                        final_name = candidate;
                        break;
                    }
                    suffix += 1;
                }
            }

            let sha = fast_file_fingerprint(&p, item.size_bytes).unwrap_or_else(|_| {
                let mut h = Sha256::new();
                h.update(item.path.as_bytes());
                h.update(item.size_bytes.to_le_bytes());
                hex_lower(&h.finalize())
            });
            let shard_note = if item.shard_count > 1 {
                format!(" ({} shards)", item.shard_count)
            } else {
                String::new()
            };
            let rec = ModelRecord {
                name: final_name.clone(),
                source: format!("external:{}:{}{shard_note}", item.source_kind, item.path),
                blob_path: item.path.clone(),
                sha256: sha,
                size_bytes: item.size_bytes,
                created_at: unix_now_string(),
            };
            self.upsert(&rec)?;
            used_names.insert(final_name.clone());
            by_canon.insert(canon, final_name.clone());
            item.name = final_name;
            item.status = "registered".to_owned();
            report.newly_registered += 1;
        }

        Ok(report)
    }

    /// Read-only scan of external GGUF caches without opening SQLite or mutating any catalog.
    /// Useful on the host when `nk` talks to a Dockerized `:8205` server.
    pub fn scan_paths_readonly(extra_roots: &[PathBuf]) -> ScanReport {
        let roots = build_scan_roots(extra_roots, true);
        scan_roots_internal(&roots)
    }
}

/// Return well-known candidate external model cache locations (`llama.cpp`, Hugging Face,
/// Ollama, LM Studio, `$LLAMA_CACHE`, `$NULKAST_EXTERNAL_DIRS`, `/data/external`, WSL2 Windows).
pub fn default_external_scan_roots() -> Vec<(String, PathBuf)> {
    build_scan_roots(&[], true)
}

fn is_path_under_blobs(data_dir: &Path, candidate: &Path) -> bool {
    let blobs_dir = data_dir.join("blobs");
    let blobs_canon = std::fs::canonicalize(&blobs_dir).unwrap_or(blobs_dir);
    let cand_canon = std::fs::canonicalize(candidate).unwrap_or_else(|_| candidate.to_path_buf());
    cand_canon.starts_with(&blobs_canon)
}

fn push_unique_root(roots: &mut Vec<(String, PathBuf)>, source: String, path: PathBuf) {
    let key = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
    if roots.iter().any(|(_, existing)| {
        let ek = std::fs::canonicalize(existing).unwrap_or_else(|_| existing.clone());
        ek == key
    }) {
        return;
    }
    roots.push((source, path));
}

fn infer_source_kind_from_path(path: &Path) -> String {
    let s = path.to_string_lossy().to_lowercase();
    if s.contains("llama.cpp") || s.contains("llama-cpp") || s.contains("llamacpp") {
        if s.contains("/mnt/c/") || s.contains("llama.cpp-win") || s.contains("appdata") {
            "llama.cpp-win".to_owned()
        } else {
            "llama.cpp".to_owned()
        }
    } else if s.contains("ollama") {
        if s.contains("/mnt/c/") || s.contains("ollama-win") {
            "ollama-win".to_owned()
        } else {
            "ollama".to_owned()
        }
    } else if s.contains("lmstudio") || s.contains("lm-studio") {
        if s.contains("/mnt/c/") || s.contains("lmstudio-win") {
            "lmstudio-win".to_owned()
        } else {
            "lmstudio".to_owned()
        }
    } else if s.contains("huggingface") || s.contains("hf-cache") {
        if s.contains("/mnt/c/") || s.contains("huggingface-win") {
            "huggingface-win".to_owned()
        } else {
            "huggingface".to_owned()
        }
    } else {
        "local".to_owned()
    }
}

fn build_scan_roots(extra_roots: &[PathBuf], include_defaults: bool) -> Vec<(String, PathBuf)> {
    let mut roots: Vec<(String, PathBuf)> = Vec::new();

    for p in extra_roots {
        let kind = infer_source_kind_from_path(p);
        push_unique_root(&mut roots, kind, p.clone());
    }

    if !include_defaults {
        return roots;
    }

    // 1. Explicit llama.cpp override ($LLAMA_CACHE)
    if let Ok(v) = std::env::var("LLAMA_CACHE") {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            push_unique_root(&mut roots, "llama.cpp".to_owned(), PathBuf::from(trimmed));
        }
    }

    // 2. Explicit NulKast external directories ($NULKAST_EXTERNAL_DIRS, colon-separated)
    if let Ok(v) = std::env::var("NULKAST_EXTERNAL_DIRS") {
        for raw in v.split(':') {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let p = PathBuf::from(trimmed);
            expand_external_mount_root(&mut roots, &p);
        }
    }

    // 3. Standard Docker read-only external mount root (/data/external)
    let docker_ext = PathBuf::from("/data/external");
    if docker_ext.is_dir() {
        expand_external_mount_root(&mut roots, &docker_ext);
    }

    // 4. Linux / WSL XDG & HOME caches
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            push_unique_root(
                &mut roots,
                "llama.cpp".to_owned(),
                PathBuf::from(trimmed).join("llama.cpp"),
            );
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let h = PathBuf::from(home);
        push_unique_root(&mut roots, "llama.cpp".to_owned(), h.join(".cache/llama.cpp"));
        push_unique_root(&mut roots, "huggingface".to_owned(), h.join(".cache/huggingface/hub"));
        push_unique_root(&mut roots, "ollama".to_owned(), h.join(".ollama/models/blobs"));
        push_unique_root(&mut roots, "lmstudio".to_owned(), h.join(".lmstudio/models"));
    }

    // System-wide Linux Ollama cache
    let sys_ollama = PathBuf::from("/usr/share/ollama/.ollama/models/blobs");
    if sys_ollama.is_dir() {
        push_unique_root(&mut roots, "ollama".to_owned(), sys_ollama);
    }

    // 5. WSL2 Windows interop paths (/mnt/c/Users/<user>/...)
    let win_users = Path::new("/mnt/c/Users");
    if let Ok(entries) = std::fs::read_dir(win_users) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_dir() {
                continue;
            }
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if matches!(
                name.to_ascii_lowercase().as_str(),
                "all users" | "default" | "default user" | "public"
            ) {
                continue;
            }
            for (kind, rel) in [
                ("llama.cpp-win", "AppData/Local/llama.cpp"),
                ("llama.cpp-win", ".cache/llama.cpp"),
                ("huggingface-win", ".cache/huggingface/hub"),
                ("ollama-win", ".ollama/models/blobs"),
                ("lmstudio-win", ".lmstudio/models"),
            ] {
                let cand = p.join(rel);
                if cand.is_dir() {
                    push_unique_root(&mut roots, kind.to_owned(), cand);
                }
            }
        }
    }

    roots
}

fn expand_external_mount_root(roots: &mut Vec<(String, PathBuf)>, p: &Path) {
    if p.file_name().and_then(|s| s.to_str()) == Some("external") && p.is_dir() {
        let mut had_subdirs = false;
        if let Ok(entries) = std::fs::read_dir(p) {
            let mut subdirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|sp| sp.is_dir())
                .collect();
            subdirs.sort();
            for sp in subdirs {
                had_subdirs = true;
                let kind = infer_source_kind_from_path(&sp);
                push_unique_root(roots, kind, sp);
            }
        }
        if !had_subdirs {
            push_unique_root(roots, "external".to_owned(), p.to_path_buf());
        }
    } else {
        let kind = infer_source_kind_from_path(p);
        push_unique_root(roots, kind, p.to_path_buf());
    }
}

fn has_gguf_magic(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

fn fast_file_fingerprint(path: &Path, total_size: u64) -> std::io::Result<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    hasher.update(total_size.to_le_bytes());

    let mut buf = vec![0u8; 1024 * 1024];
    let n1 = f.read(&mut buf)?;
    hasher.update(&buf[..n1]);

    let file_len = f.metadata()?.len();
    if file_len > buf.len() as u64 {
        let tail_start = file_len.saturating_sub(buf.len() as u64);
        f.seek(SeekFrom::Start(tail_start))?;
        let n2 = f.read(&mut buf)?;
        hasher.update(&buf[..n2]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Try to resolve friendly `name:tag` from Ollama's sibling `../manifests` tree for a blob digest.
fn resolve_ollama_manifest_tag(blob_path: &Path) -> Option<String> {
    let fname = blob_path.file_name()?.to_str()?;
    let hex = fname
        .strip_prefix("sha256-")
        .or_else(|| fname.strip_prefix("sha256_"))?;
    let expected_digest = format!("sha256:{hex}");
    let manifests_root = blob_path.parent()?.parent()?.join("manifests");
    if !manifests_root.is_dir() {
        return None;
    }

    fn walk_manifests(
        dir: &Path,
        root: &Path,
        expected_digest: &str,
        depth: usize,
    ) -> Option<String> {
        if depth > 6 {
            return None;
        }
        let entries = std::fs::read_dir(dir).ok()?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if let Some(found) = walk_manifests(&p, root, expected_digest, depth + 1) {
                    return Some(found);
                }
            } else if p.is_file()
                && let Ok(text) = std::fs::read_to_string(&p)
                && text.contains(expected_digest)
                && let Ok(rel) = p.strip_prefix(root)
            {
                let parts: Vec<&str> = rel
                    .iter()
                    .filter_map(|os| os.to_str())
                    .collect();
                // Standard Ollama layout: <registry>/<namespace>/<model>/<tag>
                if parts.len() >= 2 {
                    let tag = parts[parts.len() - 1];
                    let model = parts[parts.len() - 2];
                    let ns = if parts.len() >= 3 && parts[parts.len() - 3] != "library" {
                        format!("{}/", parts[parts.len() - 3])
                    } else {
                        String::new()
                    };
                    return Some(format!("{ns}{model}:{tag}"));
                }
            }
        }
        None
    }

    walk_manifests(&manifests_root, &manifests_root, &expected_digest, 0)
}

fn derive_scanned_model_name(source_kind: &str, path: &Path, split_prefix: Option<&str>) -> String {
    let prefix = match source_kind {
        "llama.cpp" | "llama.cpp-win" => "llamacpp",
        "ollama" | "ollama-win" => "ollama-local",
        "huggingface" | "huggingface-win" => "hf-cache",
        "lmstudio" | "lmstudio-win" => "lmstudio",
        _ => "local",
    };

    if prefix == "ollama-local" {
        if let Some(tag) = resolve_ollama_manifest_tag(path) {
            return format!("{prefix}:{tag}");
        }
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("model");
        let short = &fname[..fname.len().min(19)];
        return format!("{prefix}:{short}");
    }

    let raw_stem = if let Some(sp) = split_prefix {
        sp.to_owned()
    } else {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_owned()
    };
    let clean: String = raw_stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':') {
                c
            } else {
                '-'
            }
        })
        .collect();
    format!("{prefix}:{clean}")
}

fn scan_roots_internal(roots: &[(String, PathBuf)]) -> ScanReport {
    let mut searched_roots = Vec::new();
    let mut found = Vec::new();
    let mut warnings = Vec::new();
    let mut seen_canon_files: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    let mut seen_split_keys: std::collections::HashSet<(PathBuf, String, usize)> =
        std::collections::HashSet::new();

    for (source_kind, root) in roots {
        let exists = root.is_dir();
        searched_roots.push(ScanRootInfo {
            source: source_kind.clone(),
            path: root.to_string_lossy().into_owned(),
            exists,
        });
        if !exists {
            continue;
        }

        let mut candidate_files: Vec<PathBuf> = Vec::new();
        let mut visited_dirs: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
        collect_candidate_files(root, source_kind, 0, &mut visited_dirs, &mut candidate_files);
        // Prefer `.gguf` human-readable paths (e.g. HF snapshots symlinks) before opaque blob hashes.
        candidate_files.sort_by(|a, b| {
            let a_gguf = a
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            let b_gguf = b
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            b_gguf.cmp(&a_gguf).then_with(|| a.cmp(b))
        });

        for file_path in candidate_files {
            let Some(fname) = file_path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let rel_str = file_path
                .strip_prefix(root)
                .unwrap_or(&file_path)
                .to_string_lossy();
            let is_gguf_ext = file_path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));

            if is_gguf_ext && is_auxiliary_gguf(&rel_str) {
                continue;
            }

            // Handle multi-shard GGUF (`*-00001-of-NNNNN.gguf`) as one logical model.
            if is_gguf_ext
                && let Some(split) = parse_split_gguf(fname)
                && let Some(parent) = file_path.parent()
            {
                let parent_canon = std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
                let split_key = (parent_canon, split.file_prefix.clone(), split.count);
                if !seen_split_keys.insert(split_key) {
                    continue;
                }
                let first_shard = parent.join(split.local_shard_name(1));
                let mut total_bytes: u64 = 0;
                let mut missing_shards = Vec::new();
                for idx in 1..=split.count {
                    let sp = parent.join(split.local_shard_name(idx));
                    match std::fs::metadata(&sp) {
                        Ok(meta) if meta.is_file() && meta.len() > 0 => {
                            total_bytes += meta.len();
                        }
                        _ => missing_shards.push(idx),
                    }
                }
                if !missing_shards.is_empty() {
                    warnings.push(format!(
                        "Skipping incomplete split GGUF {} in {} (missing shard(s): {:?})",
                        split.file_prefix,
                        parent.display(),
                        missing_shards
                    ));
                    continue;
                }
                if !has_gguf_magic(&first_shard) {
                    warnings.push(format!(
                        "Skipping invalid GGUF header on split shard 1: {}",
                        first_shard.display()
                    ));
                    continue;
                }
                let canon = std::fs::canonicalize(&first_shard).unwrap_or_else(|_| first_shard.clone());
                if !seen_canon_files.insert(canon) {
                    continue;
                }
                let name = derive_scanned_model_name(source_kind, &first_shard, Some(&split.file_prefix));
                found.push(ScannedModel {
                    name,
                    source_kind: source_kind.clone(),
                    path: first_shard.to_string_lossy().into_owned(),
                    size_bytes: total_bytes,
                    shard_count: split.count,
                    status: "discovered".to_owned(),
                });
                continue;
            }

            let Ok(meta) = std::fs::metadata(&file_path) else {
                continue;
            };
            if !meta.is_file() || meta.len() < 32 {
                continue;
            }
            if !has_gguf_magic(&file_path) {
                continue;
            }
            let canon = std::fs::canonicalize(&file_path).unwrap_or_else(|_| file_path.clone());
            if !seen_canon_files.insert(canon) {
                continue;
            }
            let name = derive_scanned_model_name(source_kind, &file_path, None);
            found.push(ScannedModel {
                name,
                source_kind: source_kind.clone(),
                path: file_path.to_string_lossy().into_owned(),
                size_bytes: meta.len(),
                shard_count: 1,
                status: "discovered".to_owned(),
            });
        }
    }

    ScanReport {
        searched_roots,
        found,
        newly_registered: 0,
        already_registered: 0,
        warnings,
    }
}

fn collect_candidate_files(
    dir: &Path,
    source_kind: &str,
    depth: usize,
    visited_dirs: &mut std::collections::HashSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) {
    if depth > 6 {
        return;
    }
    let dir_canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    if !visited_dirs.insert(dir_canon) {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let is_ollama = source_kind.starts_with("ollama");
    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(meta) = std::fs::metadata(&p) else {
            continue;
        };
        if meta.is_dir() {
            let skip = p
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| matches!(n, ".git" | "node_modules" | "target" | ".locks"));
            if !skip {
                collect_candidate_files(&p, source_kind, depth + 1, visited_dirs, out);
            }
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = fname.to_ascii_lowercase();
        if lower.ends_with(".gguf")
            || (is_ollama && (lower.starts_with("sha256-") || lower.starts_with("sha256_")))
        {
            out.push(p);
        }
    }
}

fn classify_model_category(id: &str, tags: &[String]) -> &'static str {
    let s = format!("{} {}", id.to_lowercase(), tags.join(" ").to_lowercase());
    if s.contains("embed") || s.contains("bge-") || s.contains("e5-") || s.contains("rerank") {
        return "Embeddings";
    }
    if s.contains("vision") || s.contains("vl") || s.contains("llava") || s.contains("multimodal") || s.contains("image-text") {
        return "Vision / Multimodal";
    }
    if s.contains("coder") || s.contains("code") || s.contains("starcoder") || s.contains("codellama") {
        return "Coding";
    }
    if s.contains("r1") || s.contains("reason") || s.contains("think") || s.contains("qwq") || s.contains("math") {
        return "Reasoning";
    }
    if s.contains("135m") || s.contains("360m") || s.contains("0.5b") || s.contains("0.6b") || s.contains("1b") || s.contains("1.5b") || s.contains("mini") || s.contains("tiny") || s.contains("smol") {
        return "Small / Edge";
    }
    "Chat / General"
}

fn extract_param_size(id: &str) -> String {
    for part in id.split(['-', '_', '/', '.']) {
        let up = part.to_uppercase();
        if (up.ends_with('B') || up.ends_with('M')) && up.len() <= 5 {
            let num = &up[..up.len() - 1];
            if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
                return up;
            }
        }
    }
    "GGUF".to_owned()
}

fn unix_now_string() -> String {
    let dur = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    format!("{}", dur.as_secs())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SplitGgufSpec {
    remote_prefix: String,
    file_prefix: String,
    ext: String,
    count: usize,
}

impl SplitGgufSpec {
    fn remote_shard_path(&self, shard_1based: usize) -> String {
        format!(
            "{}-{:05}-of-{:05}{}",
            self.remote_prefix, shard_1based, self.count, self.ext
        )
    }

    fn local_shard_name(&self, shard_1based: usize) -> String {
        format!(
            "{}-{:05}-of-{:05}{}",
            self.file_prefix, shard_1based, self.count, self.ext
        )
    }
}

/// Detect standard multi-shard GGUF filenames like `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`
/// (with or without a subdirectory prefix such as `Q4_K_M/...`).
fn parse_split_gguf(path: &str) -> Option<SplitGgufSpec> {
    if path.len() < 20 {
        return None;
    }
    let ext_start = path.len() - 5;
    if !path[ext_start..].eq_ignore_ascii_case(".gguf") {
        return None;
    }
    let ext = &path[ext_start..];
    let stem = &path[..ext_start];
    // Suffix must be `-DDDDD-of-DDDDD` (15 bytes).
    if stem.len() <= 15 {
        return None;
    }
    let split_part = &stem[stem.len() - 15..];
    let bytes = split_part.as_bytes();
    if bytes[0] != b'-' || &bytes[6..10] != b"-of-" {
        return None;
    }
    let idx_str = &split_part[1..6];
    let cnt_str = &split_part[10..15];
    if !idx_str.bytes().all(|b| b.is_ascii_digit()) || !cnt_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: usize = idx_str.parse().ok()?;
    let count: usize = cnt_str.parse().ok()?;
    if count < 2 || idx < 1 || idx > count {
        return None;
    }
    let remote_prefix = &stem[..stem.len() - 15];
    if remote_prefix.is_empty() {
        return None;
    }
    let file_prefix = remote_prefix.rsplit('/').next().unwrap_or(remote_prefix);
    if file_prefix.is_empty() {
        return None;
    }
    Some(SplitGgufSpec {
        remote_prefix: remote_prefix.to_owned(),
        file_prefix: file_prefix.to_owned(),
        ext: ext.to_owned(),
        count,
    })
}

fn is_auxiliary_gguf(path: &str) -> bool {
    let lower_full = path.to_lowercase();
    let base = lower_full.rsplit('/').next().unwrap_or(&lower_full);
    lower_full.starts_with("mtp/")
        || lower_full.contains("/mtp/")
        || base.starts_with("mmproj")
        || base.starts_with("mtp-")
        || base.starts_with("dflash-")
        || base.starts_with("imatrix")
        || base.contains("-mmproj")
        || base.contains("imatrix")
}

fn select_best_hf_gguf(entries: &[HfTreeEntry]) -> Option<String> {
    let all_ggufs: Vec<&HfTreeEntry> = entries
        .iter()
        .filter(|e| e.entry_type == "file" && e.path.to_lowercase().ends_with(".gguf"))
        .collect();
    if all_ggufs.is_empty() {
        return None;
    }
    let mut ggufs: Vec<&HfTreeEntry> = all_ggufs
        .iter()
        .copied()
        .filter(|e| !is_auxiliary_gguf(&e.path))
        .collect();
    if ggufs.is_empty() {
        return None;
    }
    // Sort deterministically so `-00001-of-NNNNN` always precedes shard 2/3.
    ggufs.sort_by(|a, b| a.path.cmp(&b.path));

    // Prefer Q4_K_M -> Q4_K -> Q4_0 -> Q8_0 -> smallest file
    for pref in ["q4_k_m", "q4_k", "q4_0", "q8_0"] {
        if let Some(found) = ggufs.iter().find(|e| e.path.to_lowercase().contains(pref)) {
            return Some(found.path.clone());
        }
    }
    ggufs.sort_by_key(|e| e.size);
    Some(ggufs[0].path.clone())
}

fn sanitize_split_dir_name(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_split_gguf_variants() {
        assert!(parse_split_gguf("Qwen3.5-9B-Q6_K.gguf").is_none());
        assert!(parse_split_gguf("model-00001-of-00001.gguf").is_none());
        assert!(parse_split_gguf("model-00004-of-00003.gguf").is_none());

        let s = parse_split_gguf("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf").unwrap();
        assert_eq!(s.count, 3);
        assert_eq!(s.file_prefix, "Qwen4-35B-A3B-Q4_K_M");
        assert_eq!(s.remote_shard_path(1), "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf");
        assert_eq!(s.remote_shard_path(2), "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf");
        assert_eq!(s.remote_shard_path(3), "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");

        // Subdirectory path + non-first shard normalizes cleanly.
        let sub = parse_split_gguf("Q4_K_M/Model-00002-of-00002.gguf").unwrap();
        assert_eq!(sub.count, 2);
        assert_eq!(sub.remote_shard_path(1), "Q4_K_M/Model-00001-of-00002.gguf");
        assert_eq!(sub.local_shard_name(1), "Model-00001-of-00002.gguf");
    }

    #[test]
    fn select_best_hf_gguf_skips_aux_and_picks_q4_k_m_shard_1() {
        let mk = |path: &str, size: u64| HfTreeEntry {
            entry_type: "file".into(),
            path: path.into(),
            size,
        };
        let entries = vec![
            mk("mmproj-Qwen4-35B-A3B-Q8_0.gguf", 585_000_000),
            mk("mtp-Qwen4-35B-A3B-Q4_0.gguf", 1_036_000_000),
            mk("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf", 26_693_000_000),
            mk("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 10_400_000),
            mk("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf", 4_670_000_000),
        ];
        assert_eq!(
            select_best_hf_gguf(&entries).as_deref(),
            Some("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
        );

        // Unsloth subdirectory layout: root has mmproj (clip), MTP/ has dflash Q4_K_M, UD-Q4_K_M/ has the real model
        let unsloth = vec![
            mk("mmproj-BF16.gguf", 585_000_000),
            mk("mmproj-F16.gguf", 585_000_000),
            mk("MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", 800_000_000),
            mk("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", 11_520_000_000),
            mk("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", 23_660_000_000),
        ];
        assert_eq!(
            select_best_hf_gguf(&unsloth).as_deref(),
            Some("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
        );

        // Never fall back to mmproj (architecture: clip) if only auxiliary files exist
        assert_eq!(select_best_hf_gguf(&[mk("mmproj-F16.gguf", 585_000_000)]), None);
    }

    #[test]
    fn remove_cleans_up_all_split_shards() {
        let tmp = std::env::temp_dir().join(format!("nk_hub_split_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let hub = ModelHub::open(&tmp).unwrap();
        let split_dir = tmp.join("blobs").join("splits").join("demo_split");
        std::fs::create_dir_all(&split_dir).unwrap();
        let s1 = split_dir.join("Demo-Q4_K_M-00001-of-00003.gguf");
        let s2 = split_dir.join("Demo-Q4_K_M-00002-of-00003.gguf");
        let s3 = split_dir.join("Demo-Q4_K_M-00003-of-00003.gguf");
        std::fs::write(&s1, b"s1").unwrap();
        std::fs::write(&s2, b"s222").unwrap();
        std::fs::write(&s3, b"s33333").unwrap();

        hub.upsert(&ModelRecord {
            name: "hf:org/demo".into(),
            source: "huggingface:org/demo/Demo-Q4_K_M-00001-of-00003.gguf (3 shards)".into(),
            blob_path: s1.to_string_lossy().into_owned(),
            sha256: "abc".into(),
            size_bytes: 11,
            created_at: "0".into(),
        })
        .unwrap();

        let freed = hub.remove("hf:org/demo").unwrap();
        assert_eq!(freed, 11);
        assert!(!s1.exists());
        assert!(!s2.exists());
        assert!(!s3.exists());
        assert!(!split_dir.exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn scan_external_links_ggufs_and_remove_preserves_external_files() {
        let pid = std::process::id();
        let tmp_data = std::env::temp_dir().join(format!("nk_hub_scan_data_{pid}"));
        let tmp_llama = std::env::temp_dir().join(format!("nk_hub_scan_llama.cpp_{pid}"));
        let _ = std::fs::remove_dir_all(&tmp_data);
        let _ = std::fs::remove_dir_all(&tmp_llama);
        std::fs::create_dir_all(&tmp_llama).unwrap();

        // 1. Valid single GGUF file (llama.cpp cache naming)
        let single = tmp_llama.join("unsloth_Qwen3-8B-GGUF_Qwen3-8B-Q4_K_M.gguf");
        std::fs::write(&single, b"GGUF\x03\x00\x00\x00dummy-weights-payload-0123456789abcdef").unwrap();

        // 2. Auxiliary mmproj file (must be skipped)
        let mmproj = tmp_llama.join("mmproj-Qwen3-8B-F16.gguf");
        std::fs::write(&mmproj, b"GGUF\x03\x00\x00\x00auxiliary-clip-projector-payload").unwrap();

        // 3. Non-GGUF etag file (must be skipped)
        std::fs::write(tmp_llama.join("unsloth_Qwen3-8B.etag"), b"\"etag123\"").unwrap();

        // 4. Complete 2-shard split GGUF
        let sh1 = tmp_llama.join("Mixtral-Q4_K_M-00001-of-00002.gguf");
        let sh2 = tmp_llama.join("Mixtral-Q4_K_M-00002-of-00002.gguf");
        std::fs::write(&sh1, b"GGUF\x03\x00\x00\x00shard-one-payload-0123456789").unwrap();
        std::fs::write(&sh2, b"GGUF\x03\x00\x00\x00shard-two-payload-0123456789").unwrap();

        // 5. Incomplete split GGUF (shard 2 of 2 missing -> warning, not registered)
        let inc1 = tmp_llama.join("Broken-Q4_K_M-00001-of-00002.gguf");
        std::fs::write(&inc1, b"GGUF\x03\x00\x00\x00incomplete-shard-payload-012345").unwrap();

        let hub = ModelHub::open(&tmp_data).unwrap();
        let report = hub.scan_external(std::slice::from_ref(&tmp_llama), true).unwrap();

        assert!(report.newly_registered >= 2);
        assert!(report.warnings.iter().any(|w| w.contains("Broken-Q4_K_M")));
        assert!(report.found.iter().any(|m| m.name == "llamacpp:unsloth_Qwen3-8B-GGUF_Qwen3-8B-Q4_K_M" && m.status == "registered"));
        assert!(report.found.iter().any(|m| m.name == "llamacpp:Mixtral-Q4_K_M" && m.shard_count == 2 && m.status == "registered"));
        assert!(!report.found.iter().any(|m| m.name.contains("mmproj")));

        // Idempotent second scan reports already_registered and adds 0 new rows.
        let report2 = hub.scan_external(std::slice::from_ref(&tmp_llama), true).unwrap();
        assert_eq!(report2.newly_registered, 0);
        assert!(report2.already_registered >= 2);

        // ModelHub::resolve() points straight to the external file (zero copy).
        let resolved = hub.resolve("llamacpp:unsloth_Qwen3-8B-GGUF_Qwen3-8B-Q4_K_M").unwrap();
        assert_eq!(resolved, single);

        // Removing an external linked model MUST unregister only and NEVER delete the external file!
        let freed = hub.remove("llamacpp:unsloth_Qwen3-8B-GGUF_Qwen3-8B-Q4_K_M").unwrap();
        assert_eq!(freed, 0);
        assert!(single.exists(), "external llama.cpp file must never be deleted on nk rm");

        let _ = std::fs::remove_dir_all(&tmp_data);
        let _ = std::fs::remove_dir_all(&tmp_llama);
    }
}

//! Async Model Hub: Ollama OCI Registry + Hugging Face Hub + Content-Addressed Store + SQLite WAL Catalog.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use forge_core::{ForgeError, Result};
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
        .map_err(|e| ForgeError::Hub(format!("sqlite init: {e}")))?;

        let client = Client::builder()
            .user_agent("ForgeLLM/0.1")
            .build()
            .map_err(|e| ForgeError::Hub(format!("http client: {e}")))?;

        Ok(Self { data_dir, client })
    }

    fn open_db(data_dir: &Path) -> Result<Connection> {
        Connection::open(data_dir.join("catalog.db"))
            .map_err(|e| ForgeError::Hub(format!("sqlite open: {e}")))
    }

    pub fn list(&self) -> Result<Vec<ModelRecord>> {
        let conn = Self::open_db(&self.data_dir)?;
        let mut stmt = conn
            .prepare("SELECT name, source, blob_path, sha256, size_bytes, created_at FROM models ORDER BY name")
            .map_err(|e| ForgeError::Hub(e.to_string()))?;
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
            .map_err(|e| ForgeError::Hub(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| ForgeError::Hub(e.to_string()))?);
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
            .map_err(|_| ForgeError::Missing(format!("model '{name}' not found in catalog")))?;
        let p = PathBuf::from(path);
        if !p.exists() {
            return Err(ForgeError::Missing(format!(
                "blob for '{name}' missing at {}",
                p.display()
            )));
        }
        Ok(p)
    }

    /// Remove model from catalog and delete its blob file if no other tag references it.
    pub fn remove(&self, name: &str) -> Result<u64> {
        let conn = Self::open_db(&self.data_dir)?;
        let (blob_path, size_bytes): (String, i64) = conn
            .query_row(
                "SELECT blob_path, size_bytes FROM models WHERE name = ?1",
                params![name],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .map_err(|_| ForgeError::Missing(format!("model '{name}' not in catalog")))?;
        conn.execute("DELETE FROM models WHERE name = ?1", params![name])
            .map_err(|e| ForgeError::Hub(e.to_string()))?;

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
        .map_err(|e| ForgeError::Hub(e.to_string()))?;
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
            .map_err(|e| ForgeError::Hub(format!("ollama manifest request: {e}")))?;

        if !resp.status().is_success() {
            return Err(ForgeError::Hub(format!(
                "ollama manifest HTTP {} for {manifest_url}",
                resp.status()
            )));
        }
        let manifest: OciManifest = resp
            .json()
            .await
            .map_err(|e| ForgeError::Hub(format!("ollama manifest JSON: {e}")))?;

        let model_layer = manifest
            .layers
            .iter()
            .find(|l| l.media_type == "application/vnd.ollama.image.model")
            .ok_or_else(|| ForgeError::Hub("no GGUF model layer in Ollama manifest".into()))?;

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

        let filename = match explicit_file {
            Some(f) => f,
            None => {
                on_progress(PullProgress {
                    phase: "Discovering best GGUF quantization".into(),
                    downloaded_bytes: 0,
                    total_bytes: None,
                });
                self.discover_hf_gguf(repo, token.as_deref()).await?
            }
        };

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

    async fn discover_hf_gguf(&self, repo: &str, token: Option<&str>) -> Result<String> {
        let url = format!("https://huggingface.co/api/models/{repo}/tree/main");
        let mut req = self.client.get(&url);
        if let Some(t) = token {
            req = req.bearer_auth(t);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| ForgeError::Hub(format!("hf tree request: {e}")))?;
        if !resp.status().is_success() {
            return Err(ForgeError::Hub(format!(
                "hf tree HTTP {} for {url}",
                resp.status()
            )));
        }
        let entries: Vec<HfTreeEntry> = resp
            .json()
            .await
            .map_err(|e| ForgeError::Hub(format!("hf tree JSON: {e}")))?;
        let mut ggufs: Vec<&HfTreeEntry> = entries
            .iter()
            .filter(|e| e.entry_type == "file" && e.path.to_lowercase().ends_with(".gguf"))
            .collect();
        if ggufs.is_empty() {
            return Err(ForgeError::Hub(format!("no .gguf files found in HF repo {repo}")));
        }
        // Prefer Q4_K_M -> Q4_0 -> Q8_0 -> smallest file
        for pref in ["q4_k_m", "q4_0", "q8_0"] {
            if let Some(found) = ggufs.iter().find(|e| e.path.to_lowercase().contains(pref)) {
                return Ok(found.path.clone());
            }
        }
        ggufs.sort_by_key(|e| e.size);
        Ok(ggufs[0].path.clone())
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
            .map_err(|e| ForgeError::Hub(format!("download request failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(ForgeError::Hub(format!(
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
            .map_err(|e| ForgeError::Hub(format!("stream read: {e}")))?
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
            return Err(ForgeError::Hub(format!(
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
            .map_err(|e| ForgeError::Hub(e.to_string()))?;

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
            .map_err(|e| ForgeError::Hub(e.to_string()))?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| ForgeError::Hub(e.to_string()))?);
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
        let tx = conn.transaction().map_err(|e| ForgeError::Hub(e.to_string()))?;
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
            .map_err(|e| ForgeError::Hub(e.to_string()))?;
        }
        tx.commit().map_err(|e| ForgeError::Hub(e.to_string()))?;
        Ok(records.len())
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

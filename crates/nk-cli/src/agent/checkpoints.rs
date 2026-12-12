//! Surgical per-turn checkpoints for `/diff`, `/undo`, `/redo`, and `/rewind`.
//!
//! Unlike naive `git checkout -- .` (which destroys a developer's pre-existing uncommitted work),
//! `TurnCheckpointer` records exact pre-turn bytes of every file touched by `write_file`/`edit_file`
//! (working even outside Git repositories!) AND snapshots pre-existing dirty tracked files before
//! `run_command` so `/undo` only reverts changes made during that turn and `/redo` restores them cleanly.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MAX_UNDO_TURNS: usize = 24;
const MAX_SNAPSHOT_FILE_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Debug, Clone, Default)]
struct TurnSnapshot {
    /// Conversation `messages.len()` before this user turn began (used by `/rewind`).
    msg_len_before: usize,
    /// Conversation messages popped during `/rewind` so `/redo` can restore them if desired.
    rewound_messages: Vec<serde_json::Value>,
    /// Exact file states prior to mutation in this turn (`None` = file did not exist before).
    file_states: BTreeMap<PathBuf, Option<Vec<u8>>>,
    /// Whether an arbitrary shell command (`run_command`) executed during this turn.
    shell_ran: bool,
    /// Untracked files present right before `run_command` executed.
    untracked_before: BTreeSet<String>,
    /// Pre-existing dirty tracked files and their contents BEFORE `run_command` executed,
    /// so reverting shell changes never clobbers the developer's own prior uncommitted work!
    preexisting_dirty: BTreeMap<PathBuf, Option<Vec<u8>>>,
}

impl TurnSnapshot {
    fn has_mutations(&self) -> bool {
        !self.file_states.is_empty() || self.shell_ran
    }
}

#[derive(Debug, Default)]
pub struct TurnCheckpointer {
    workspace: PathBuf,
    is_git: bool,
    current: Option<TurnSnapshot>,
    undo_stack: Vec<TurnSnapshot>,
    redo_stack: Vec<TurnSnapshot>,
}

impl TurnCheckpointer {
    pub fn new(workspace: PathBuf) -> Self {
        let is_git = Command::new("git")
            .args(["rev-parse", "--is-inside-work-tree"])
            .current_dir(&workspace)
            .output()
            .is_ok_and(|o| o.status.success());
        Self {
            workspace,
            is_git,
            current: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
        }
    }

    #[cfg(test)]
    pub fn is_git(&self) -> bool {
        self.is_git
    }

    fn run_git_lines(&self, args: &[&str], max_bytes: usize) -> Option<Vec<String>> {
        if !self.is_git {
            return None;
        }
        let mut child = Command::new("git")
            .args(args)
            .current_dir(&self.workspace)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let mut out_pipe = child.stdout.take();
        let reader = std::thread::spawn(move || {
            let mut captured = Vec::new();
            if let Some(ref mut p) = out_pipe {
                let mut chunk = [0u8; 4096];
                while let Ok(n) = p.read(&mut chunk) {
                    if n == 0 {
                        break;
                    }
                    if captured.len() < max_bytes {
                        let keep = (max_bytes - captured.len()).min(n);
                        captured.extend_from_slice(&chunk[..keep]);
                    }
                }
            }
            captured
        });
        // Never block the interactive CLI for more than 2 seconds on massive repos or WSL2 `/mnt/c` DrvFS!
        let deadline = Instant::now() + Duration::from_secs(2);
        let finished = loop {
            if child.try_wait().ok().flatten().is_some() {
                break true;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                break false;
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        let stdout = reader.join().unwrap_or_default();
        if !finished {
            return None;
        }
        Some(
            String::from_utf8_lossy(&stdout)
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .take(4096)
                .map(str::to_string)
                .collect(),
        )
    }

    fn list_untracked(&self) -> BTreeSet<String> {
        self.run_git_lines(&["ls-files", "--others", "--exclude-standard"], 512 * 1024)
            .unwrap_or_default()
            .into_iter()
            .collect()
    }

    fn list_dirty_tracked(&self) -> Vec<String> {
        self.run_git_lines(&["diff", "--name-only", "HEAD"], 256 * 1024)
            .or_else(|| self.run_git_lines(&["diff", "--name-only"], 256 * 1024))
            .unwrap_or_default()
    }

    fn read_capped(path: &Path) -> Option<Option<Vec<u8>>> {
        if !path.exists() {
            return Some(None);
        }
        let meta = fs::metadata(path).ok()?;
        if !meta.is_file() || meta.len() > MAX_SNAPSHOT_FILE_BYTES {
            return None;
        }
        fs::read(path).ok().map(Some)
    }

    /// Release retained checkpoint stacks (e.g. on `/clear`).
    pub fn clear(&mut self) {
        self.current = None;
        self.undo_stack.clear();
        self.redo_stack.clear();
    }

    /// Commit any pending current turn onto `undo_stack` before starting a new turn.
    fn commit_current_if_needed(&mut self) {
        if let Some(snap) = self.current.take()
            && snap.has_mutations()
        {
            if self.undo_stack.len() >= MAX_UNDO_TURNS {
                self.undo_stack.remove(0);
            }
            self.undo_stack.push(snap);
        }
    }

    /// O(1) start-of-turn marker: defers any filesystem/git inspection until a mutating tool runs.
    pub fn begin_turn_with_messages(&mut self, msg_len_before: usize) {
        self.commit_current_if_needed();
        self.current = Some(TurnSnapshot {
            msg_len_before,
            ..TurnSnapshot::default()
        });
    }

    pub fn begin_turn(&mut self) {
        self.begin_turn_with_messages(0);
    }

    /// Record exact pre-mutation bytes of `abs_path` before `write_file` or `edit_file`.
    pub fn record_before_file_write(&mut self, abs_path: &Path) {
        let snap = self.current.get_or_insert_with(TurnSnapshot::default);
        if snap.file_states.contains_key(abs_path) {
            return;
        }
        if let Some(state) = Self::read_capped(abs_path) {
            snap.file_states.insert(abs_path.to_path_buf(), state);
            self.redo_stack.clear();
        }
    }

    /// Lazily snapshot git dirty/untracked baseline right before a shell command (`run_command`).
    pub fn ensure_snapshot_before_write(&mut self) {
        let is_git = self.is_git;
        if self.current.as_ref().is_some_and(|s| s.shell_ran) {
            return;
        }
        let untracked = if is_git {
            self.list_untracked()
        } else {
            BTreeSet::new()
        };
        let mut dirty_map = BTreeMap::new();
        if is_git {
            for rel in self.list_dirty_tracked() {
                let p = self.workspace.join(&rel);
                // If already tracked in `file_states` from an earlier tool in this same turn, keep the pre-turn state.
                let already_recorded = self
                    .current
                    .as_ref()
                    .is_some_and(|s| s.file_states.contains_key(&p));
                if !already_recorded && let Some(state) = Self::read_capped(&p) {
                    dirty_map.insert(p, state);
                }
            }
        }
        let snap = self.current.get_or_insert_with(TurnSnapshot::default);
        snap.shell_ran = true;
        snap.untracked_before = untracked;
        snap.preexisting_dirty = dirty_map;
        self.redo_stack.clear();
    }

    /// Eager snapshot helper (used by unit tests).
    #[allow(dead_code)]
    pub fn snapshot_before_turn(&mut self) {
        self.begin_turn();
        self.ensure_snapshot_before_write();
    }

    /// Return unified git diff of working-tree changes (or fallback summary of tracked checkpoint edits outside git).
    pub fn diff(&self) -> Result<String, String> {
        if self.is_git {
            let out = Command::new("git")
                .args(["diff", "--no-color"])
                .current_dir(&self.workspace)
                .output()
                .map_err(|e| e.to_string())?;
            return Ok(String::from_utf8_lossy(&out.stdout).to_string());
        }
        // Non-git fallback: summarize modified files from active/latest snapshot
        let snap = self
            .current
            .as_ref()
            .filter(|s| !s.file_states.is_empty())
            .or_else(|| self.undo_stack.last());
        let Some(s) = snap else {
            return Err(
                "not inside a git repository (and no tracked tool edits in this session)".into(),
            );
        };
        let mut lines = Vec::new();
        for (p, orig) in &s.file_states {
            let rel = p.strip_prefix(&self.workspace).unwrap_or(p).display();
            match (orig, p.exists()) {
                (None, true) => lines.push(format!("+ created {rel}")),
                (Some(_), false) => lines.push(format!("- deleted {rel}")),
                (Some(before), true) => {
                    let changed = fs::read(p).ok().as_ref() != Some(before);
                    if changed {
                        lines.push(format!("~ modified {rel}"));
                    }
                }
                _ => {}
            }
        }
        Ok(lines.join("\n"))
    }

    /// Revert the most recent mutating turn surgically and push a redo snapshot!
    pub fn undo(&mut self) -> Result<String, String> {
        self.undo_internal().map(|(msg, _)| msg)
    }

    /// Revert the most recent turn AND return `(summary, Some(msg_len_before))` for `/rewind`.
    pub fn undo_with_msg_boundary(&mut self) -> Result<(String, Option<usize>), String> {
        self.undo_internal()
    }

    fn undo_internal(&mut self) -> Result<(String, Option<usize>), String> {
        self.commit_current_if_needed();
        let Some(mut snap) = self.undo_stack.pop() else {
            if !self.is_git {
                return Err("nothing to undo in this session".into());
            }
            return Err("no recorded agent changes to undo".into());
        };

        // If a shell command ran in a git repo, capture any additional files modified/created by the shell
        // into `snap.file_states` BEFORE reverting so `/redo` can restore them AND pre-existing dirty files stay safe!
        if snap.shell_ran && self.is_git {
            let now_untracked = self.list_untracked();
            for rel in now_untracked.difference(&snap.untracked_before) {
                let p = self.workspace.join(rel);
                snap.file_states.entry(p).or_insert(None);
            }
            for rel in self.list_dirty_tracked() {
                let p = self.workspace.join(&rel);
                if !snap.file_states.contains_key(&p) {
                    if let Some(pre) = snap.preexisting_dirty.get(&p) {
                        snap.file_states.insert(p, pre.clone());
                    } else {
                        // File was clean in HEAD before `run_command` modified it: read original from `git show HEAD:<rel>`
                        let head_out = Command::new("git")
                            .args(["show", &format!("HEAD:{rel}")])
                            .current_dir(&self.workspace)
                            .output()
                            .ok()
                            .filter(|o| o.status.success())
                            .map(|o| o.stdout);
                        if let Some(orig_bytes) = head_out {
                            snap.file_states.insert(p, Some(orig_bytes));
                        }
                    }
                }
            }
        }

        let mut redo_states = BTreeMap::new();
        let mut restored = 0usize;
        let mut removed = 0usize;

        for (path, before_opt) in &snap.file_states {
            if let Some(cur_state) = Self::read_capped(path) {
                redo_states.insert(path.clone(), cur_state);
            }
            match before_opt {
                Some(bytes) => {
                    if let Some(parent) = path.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    fs::write(path, bytes)
                        .map_err(|e| format!("failed to restore {}: {e}", path.display()))?;
                    restored += 1;
                }
                None => {
                    if path.is_file() && fs::remove_file(path).is_ok() {
                        removed += 1;
                    }
                }
            }
        }

        let boundary = (snap.msg_len_before > 0).then_some(snap.msg_len_before);
        self.redo_stack.push(TurnSnapshot {
            msg_len_before: snap.msg_len_before,
            rewound_messages: std::mem::take(&mut snap.rewound_messages),
            file_states: redo_states,
            shell_ran: false,
            untracked_before: BTreeSet::new(),
            preexisting_dirty: BTreeMap::new(),
        });

        let mut details = Vec::new();
        if restored > 0 {
            details.push(format!("restored {restored} file(s)"));
        }
        if removed > 0 {
            details.push(format!("removed {removed} new file(s)"));
        }
        let suffix = if details.is_empty() {
            String::new()
        } else {
            format!(" ({})", details.join(", "))
        };
        Ok((format!("Reverted working-tree changes{suffix}"), boundary))
    }

    /// Store popped conversation messages onto the top redo entry during `/rewind` so `/redo` can restore them.
    pub fn attach_rewound_messages(&mut self, msgs: Vec<serde_json::Value>) {
        if let Some(top) = self.redo_stack.last_mut() {
            top.rewound_messages = msgs;
        }
    }

    /// Re-apply the most recently undone turn's file modifications (and return any rewound messages).
    pub fn redo(&mut self) -> Result<(String, Vec<serde_json::Value>), String> {
        let Some(mut redo_snap) = self.redo_stack.pop() else {
            return Err("nothing to redo".into());
        };

        let mut undo_states = BTreeMap::new();
        let mut applied = 0usize;
        let mut deleted = 0usize;

        for (path, target_opt) in &redo_snap.file_states {
            if let Some(cur_state) = Self::read_capped(path) {
                undo_states.insert(path.clone(), cur_state);
            }
            match target_opt {
                Some(bytes) => {
                    if let Some(parent) = path.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    fs::write(path, bytes)
                        .map_err(|e| format!("failed to redo {}: {e}", path.display()))?;
                    applied += 1;
                }
                None => {
                    if path.is_file() && fs::remove_file(path).is_ok() {
                        deleted += 1;
                    }
                }
            }
        }

        let restored_msgs = std::mem::take(&mut redo_snap.rewound_messages);
        self.undo_stack.push(TurnSnapshot {
            msg_len_before: redo_snap.msg_len_before,
            rewound_messages: Vec::new(),
            file_states: undo_states,
            shell_ran: false,
            untracked_before: BTreeSet::new(),
            preexisting_dirty: BTreeMap::new(),
        });

        Ok((
            format!("Redid changes ({applied} file(s) updated, {deleted} removed)"),
            restored_msgs,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn git_checkpoint_diff_undo_redo_and_preexisting_wip_safety_work() {
        if Command::new("git").arg("--version").output().is_err() {
            let ck = TurnCheckpointer::new(std::env::temp_dir());
            assert!(!ck.is_git());
            return;
        }
        let dir = std::env::temp_dir().join(format!("nk_ckpt_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let run = |args: &[&str]| {
            let st = Command::new("git")
                .args(args)
                .current_dir(&dir)
                .status()
                .unwrap();
            assert!(st.success(), "git {args:?} failed");
        };
        run(&["init"]);
        run(&["config", "user.email", "test@nulkast.local"]);
        run(&["config", "user.name", "Test"]);
        fs::write(dir.join("a.txt"), "hello\n").unwrap();
        fs::write(dir.join("user_wip.txt"), "committed\n").unwrap();
        run(&["add", "a.txt", "user_wip.txt"]);
        run(&["commit", "-m", "init"]);

        // User makes pre-existing uncommitted WIP edits BEFORE the agent turn begins!
        fs::write(dir.join("user_wip.txt"), "precious user work\n").unwrap();

        let mut ck = TurnCheckpointer::new(dir.clone());
        assert!(ck.is_git());
        ck.snapshot_before_turn();
        fs::write(dir.join("a.txt"), "hello world\n").unwrap();
        fs::write(dir.join("new.txt"), "temp\n").unwrap();

        let d = ck.diff().unwrap();
        assert!(d.contains("+hello world"));

        // Undo MUST revert `a.txt` and `new.txt` WITHOUT destroying `user_wip.txt`!
        ck.undo().unwrap();
        assert_eq!(fs::read_to_string(dir.join("a.txt")).unwrap(), "hello\n");
        assert!(!dir.join("new.txt").exists());
        assert_eq!(
            fs::read_to_string(dir.join("user_wip.txt")).unwrap(),
            "precious user work\n",
            "/undo must NEVER clobber pre-existing dirty user files!"
        );

        // Redo MUST restore `a.txt` and `new.txt`!
        ck.redo().unwrap();
        assert_eq!(
            fs::read_to_string(dir.join("a.txt")).unwrap(),
            "hello world\n"
        );
        assert_eq!(fs::read_to_string(dir.join("new.txt")).unwrap(), "temp\n");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn non_git_file_write_undo_and_redo_work() {
        let dir = std::env::temp_dir().join(format!("nk_ckpt_nongit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let f = dir.join("code.rs");
        fs::write(&f, "v1\n").unwrap();

        let mut ck = TurnCheckpointer::new(dir.clone());
        ck.begin_turn_with_messages(3);
        ck.record_before_file_write(&f);
        fs::write(&f, "v2\n").unwrap();

        let (_, boundary) = ck.undo_with_msg_boundary().unwrap();
        assert_eq!(boundary, Some(3));
        assert_eq!(fs::read_to_string(&f).unwrap(), "v1\n");

        ck.redo().unwrap();
        assert_eq!(fs::read_to_string(&f).unwrap(), "v2\n");

        let _ = fs::remove_dir_all(&dir);
    }
}

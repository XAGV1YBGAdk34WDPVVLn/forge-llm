//! Git-backed per-turn checkpoints for `/diff` and `/undo`.

use std::collections::BTreeSet;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Default)]
pub struct TurnCheckpointer {
    workspace: PathBuf,
    is_git: bool,
    untracked_before: BTreeSet<String>,
    had_snapshot: bool,
    turn_snapshotted: bool,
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
            untracked_before: BTreeSet::new(),
            had_snapshot: false,
            turn_snapshotted: false,
        }
    }

    #[cfg(test)]
    pub fn is_git(&self) -> bool {
        self.is_git
    }

    fn list_untracked(&self) -> BTreeSet<String> {
        let Ok(mut child) = Command::new("git")
            .args(["ls-files", "--others", "--exclude-standard"])
            .current_dir(&self.workspace)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        else {
            return BTreeSet::new();
        };
        let mut out_pipe = child.stdout.take();
        let reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(ref mut p) = out_pipe {
                let _ = p.read_to_end(&mut buf);
            }
            buf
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
            return BTreeSet::new();
        }
        String::from_utf8_lossy(&stdout)
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect()
    }

    /// O(1) start-of-turn marker: defers `git ls-files` until the first mutating tool runs so
    /// chat / read-only turns have ZERO git latency!
    pub fn begin_turn(&mut self) {
        self.turn_snapshotted = false;
    }

    /// Lazily snapshot untracked files right before the first mutating tool (`edit_file`/`write_file`/`run_command`).
    pub fn ensure_snapshot_before_write(&mut self) {
        if !self.is_git || self.turn_snapshotted {
            return;
        }
        self.untracked_before = self.list_untracked();
        self.had_snapshot = true;
        self.turn_snapshotted = true;
    }

    /// Record untracked files right before an agent turn begins (eager form used by tests).
    #[allow(dead_code)]
    pub fn snapshot_before_turn(&mut self) {
        self.begin_turn();
        self.ensure_snapshot_before_write();
    }

    /// Return unified git diff of working-tree changes.
    pub fn diff(&self) -> Result<String, String> {
        if !self.is_git {
            return Err("not inside a git repository".into());
        }
        let out = Command::new("git")
            .args(["diff", "--no-color"])
            .current_dir(&self.workspace)
            .output()
            .map_err(|e| e.to_string())?;
        Ok(String::from_utf8_lossy(&out.stdout).to_string())
    }

    /// Revert tracked modifications and delete untracked files created since the last snapshot.
    pub fn undo(&mut self) -> Result<String, String> {
        if !self.is_git {
            return Err("not inside a git repository".into());
        }
        let mut removed = Vec::new();
        if self.had_snapshot {
            let now = self.list_untracked();
            for rel in now.difference(&self.untracked_before) {
                let p = self.workspace.join(rel);
                if p.is_file() && std::fs::remove_file(&p).is_ok() {
                    removed.push(rel.clone());
                }
            }
        }
        let out = Command::new("git")
            .args(["checkout", "--", "."])
            .current_dir(&self.workspace)
            .output()
            .map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        let extra = if removed.is_empty() {
            String::new()
        } else {
            format!(" (removed {} new file(s))", removed.len())
        };
        Ok(format!("Reverted working-tree changes{extra}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn git_checkpoint_diff_and_undo_work() {
        if Command::new("git").arg("--version").output().is_err() {
            // Minimal build container without `git`: verify graceful non-git behavior.
            let ck = TurnCheckpointer::new(std::env::temp_dir());
            assert!(!ck.is_git());
            assert!(ck.diff().is_err());
            return;
        }
        let dir = std::env::temp_dir().join(format!("nk_ckpt_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let run = |args: &[&str]| {
            let st = Command::new("git").args(args).current_dir(&dir).status().unwrap();
            assert!(st.success(), "git {args:?} failed");
        };
        run(&["init"]);
        run(&["config", "user.email", "test@nulkast.local"]);
        run(&["config", "user.name", "Test"]);
        std::fs::write(dir.join("a.txt"), "hello\n").unwrap();
        run(&["add", "a.txt"]);
        run(&["commit", "-m", "init"]);

        let mut ck = TurnCheckpointer::new(dir.clone());
        assert!(ck.is_git());
        ck.snapshot_before_turn();
        std::fs::write(dir.join("a.txt"), "hello world\n").unwrap();
        std::fs::write(dir.join("new.txt"), "temp\n").unwrap();

        let d = ck.diff().unwrap();
        assert!(d.contains("+hello world"));

        ck.undo().unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("a.txt")).unwrap(), "hello\n");
        assert!(!dir.join("new.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

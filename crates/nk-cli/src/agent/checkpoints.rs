//! Git-backed per-turn checkpoints for `/diff` and `/undo`.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;

#[derive(Debug, Default)]
pub struct TurnCheckpointer {
    workspace: PathBuf,
    is_git: bool,
    untracked_before: BTreeSet<String>,
    had_snapshot: bool,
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
        }
    }

    #[cfg(test)]
    pub fn is_git(&self) -> bool {
        self.is_git
    }

    fn list_untracked(&self) -> BTreeSet<String> {
        let Ok(out) = Command::new("git")
            .args(["ls-files", "--others", "--exclude-standard"])
            .current_dir(&self.workspace)
            .output()
        else {
            return BTreeSet::new();
        };
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect()
    }

    /// Record untracked files right before an agent turn begins.
    pub fn snapshot_before_turn(&mut self) {
        if !self.is_git {
            return;
        }
        self.untracked_before = self.list_untracked();
        self.had_snapshot = true;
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

//! Zed extension for Ker: starts the user's own `ker` as `ker lsp`.
//!
//! The binary comes from the worktree's `PATH` (`worktree.which("ker")`);
//! the extension fetches and installs nothing. `ker lsp` confines itself to
//! the worktree roots Zed sends at `initialize`, and never runs a compiler,
//! `pkg-config`, tests or native builds.
use zed_extension_api::{self as zed, LanguageServerId, Result};

struct KerExtension;

impl zed::Extension for KerExtension {
    fn new() -> Self {
        KerExtension
    }

    fn language_server_command(&mut self, _id: &LanguageServerId, worktree: &zed::Worktree) -> Result<zed::Command> {
        let command = worktree
            .which("ker")
            .ok_or_else(|| "`ker` is not on PATH. Install Ker (`cargo install --path .` in a Ker checkout) and restart Zed.".to_string())?;
        Ok(zed::Command { command, args: vec!["lsp".to_string()], env: Vec::new() })
    }
}

zed::register_extension!(KerExtension);

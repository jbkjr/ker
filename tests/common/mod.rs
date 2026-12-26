#![allow(dead_code)]

use std::io;
use std::process::{Child, Command, ExitStatus, Output};
use std::time::{Duration, Instant};

const BUSY_RETRY_DELAY: Duration = Duration::from_millis(20);
const BUSY_RETRY_BUDGET: Duration = Duration::from_secs(5);

/// Start a [`Command`] whose executable was built inside this test process,
/// retrying briefly on [`io::ErrorKind::ExecutableFileBusy`] (`ETXTBSY`).
///
/// In-process builds (`native::build_binary`, `BuildCoordinator::build_native`)
/// copy the linked binary into place through a write descriptor owned by this
/// process. On Linux, another test thread starting a child at that moment can
/// inherit a close-on-exec copy of that descriptor until the child finishes
/// `exec`, causing `execve` to fail with `ETXTBSY` for a brief window. Retrying
/// only on `ExecutableFileBusy` waits out that window without ever running a
/// started program twice.
pub trait BuiltCommandExt {
    fn spawn_built(&mut self) -> io::Result<Child>;
    fn output_built(&mut self) -> io::Result<Output>;
    fn status_built(&mut self) -> io::Result<ExitStatus>;
}

impl BuiltCommandExt for Command {
    fn spawn_built(&mut self) -> io::Result<Child> {
        retry_busy(|| self.spawn())
    }

    fn output_built(&mut self) -> io::Result<Output> {
        retry_busy(|| self.output())
    }

    fn status_built(&mut self) -> io::Result<ExitStatus> {
        retry_busy(|| self.status())
    }
}

/// `start`, tried again for as long as it fails with
/// [`io::ErrorKind::ExecutableFileBusy`], up to a few seconds. Any other
/// result is returned as it is, at once.
pub fn retry_busy<T>(mut start: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    let deadline = Instant::now() + BUSY_RETRY_BUDGET;
    loop {
        match start() {
            Err(err) if err.kind() == io::ErrorKind::ExecutableFileBusy => {
                let now = Instant::now();
                if now >= deadline {
                    return Err(err);
                }
                std::thread::sleep(BUSY_RETRY_DELAY.min(deadline - now));
            }
            other => return other,
        }
    }
}

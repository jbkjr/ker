//! Runs the program `ker run` built, and stops it if Ker itself is stopped.
//!
//! Ker waits for the program and reports its exit status. A caller that
//! gives up on the run (a time limit, a process manager) often stops only
//! the process it started, and may use a signal Ker cannot catch. The
//! program must not run on with nobody waiting for it.
//!
//! On Linux and macOS three processes take part beside the program:
//!
//! - Ker holds the write end of a pipe, the lifeline, and writes nothing to
//!   it. That end closes when Ker ends, however it ends.
//! - A holder reads the lifeline and exits when it closes.
//! - A supervisor is the parent of the holder and of the program, and waits
//!   for whichever ends first. If the program ends, it sends the program's
//!   wait status to Ker, which then closes the lifeline. If the holder ends,
//!   it kills the program: Ker is gone, or the holder was killed and nothing
//!   would notice Ker going.
//!
//! The supervisor signals only its own children, and only before it has
//! collected them, so a process id it uses cannot have passed to another
//! process. A signal to the whole process group still reaches the program
//! itself, and what the program does with it is the program's business. If
//! the supervisor is killed, by itself or with Ker (a signal to every process
//! named `ker` does that), the program runs on. If Ker ends while a helper is
//! stopped by itself, the program runs on until that helper is continued.

use std::ffi::OsString;
use std::io;
use std::path::Path;
use std::process::ExitStatus;

/// Runs the file at `program` with `args` on this process's standard
/// streams, waits for it and returns its exit status. Runs in one process
/// take turns.
pub fn status(program: &Path, args: &[OsString]) -> io::Result<ExitStatus> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    return supervised::status(program, args);
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    return std::process::Command::new(program).args(args).status();
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod supervised {
    use std::ffi::{c_void, CString, OsStr, OsString};
    use std::fs::File;
    use std::io::{self, Read};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::raw::{c_char, c_int};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::process::ExitStatusExt;
    use std::path::Path;
    use std::process::ExitStatus;
    use std::sync::Mutex;

    /// Held for the length of a run: the helpers of two runs at once would
    /// hold each other's lifeline open.
    static ONE_RUN: Mutex<()> = Mutex::new(());

    const F_SETFD: c_int = 2;
    const FD_CLOEXEC: c_int = 1;
    const EINTR: c_int = 4;
    const SIGKILL: c_int = 9;
    const SIGPIPE: c_int = 13;
    const SIGCHLD: c_int = if cfg!(target_os = "macos") { 20 } else { 17 };
    const SIG_DFL: usize = 0;

    extern "C" {
        fn pipe(fds: *mut c_int) -> c_int;
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        fn fork() -> c_int;
        fn execv(path: *const c_char, argv: *const *const c_char) -> c_int;
        fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
        fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
        fn close(fd: c_int) -> c_int;
        fn kill(pid: c_int, sig: c_int) -> c_int;
        fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
        fn signal(sig: c_int, handler: usize) -> usize;
        fn _exit(code: c_int) -> !;
    }

    /// What Ker is sent about the run: a kind and a value.
    type Report = [c_int; 2];
    /// The program ended; the value is its wait status.
    const ENDED: c_int = 0;
    /// The program could not be started; the value is the system's error.
    const NOT_STARTED: c_int = 1;

    /// A pipe, read end first. Neither end passes into a program that one of
    /// its holders starts.
    fn pipe_pair() -> io::Result<(OwnedFd, OwnedFd)> {
        let mut ends: [c_int; 2] = [-1; 2];
        // SAFETY: `pipe` fills the two descriptors.
        if unsafe { pipe(ends.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: both descriptors are open, and nothing else owns them.
        let pair = unsafe { (OwnedFd::from_raw_fd(ends[0]), OwnedFd::from_raw_fd(ends[1])) };
        for end in ends {
            // SAFETY: `end` is an open descriptor.
            if unsafe { fcntl(end, F_SETFD, FD_CLOEXEC) } != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(pair)
    }

    fn c_string(s: &OsStr) -> io::Result<CString> {
        CString::new(s.as_bytes()).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "an argument holds a NUL byte"))
    }

    fn errno() -> c_int {
        io::Error::last_os_error().raw_os_error().unwrap_or(0)
    }

    pub fn status(program: &Path, args: &[OsString]) -> io::Result<ExitStatus> {
        let _turn = ONE_RUN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        // Whatever the forked processes need is made here: they cannot
        // allocate (see `supervise`).
        let path = c_string(program.as_os_str())?;
        let args = args.iter().map(|a| c_string(a)).collect::<io::Result<Vec<CString>>>()?;
        let mut argv: Vec<*const c_char> = Vec::with_capacity(args.len() + 2);
        argv.push(path.as_ptr());
        argv.extend(args.iter().map(|a| a.as_ptr()));
        argv.push(std::ptr::null());
        let (life_from, life) = pipe_pair()?;
        let (report_from, report) = pipe_pair()?;

        // SAFETY: the child calls `supervise`, which does not return; `path`
        // and `argv` are valid in its copy of this process's memory.
        let supervisor = unsafe {
            let pid = fork();
            if pid == 0 {
                supervise(path.as_ptr(), argv.as_ptr(), life_from.as_raw_fd(), life.as_raw_fd(), report_from.as_raw_fd(), report.as_raw_fd());
            }
            pid
        };
        if supervisor < 0 {
            return Err(io::Error::last_os_error());
        }
        // Ker keeps the lifeline's write end and the report's read end.
        drop(life_from);
        drop(report);
        let mut bytes = [0u8; std::mem::size_of::<Report>()];
        let read = File::from(report_from).read_exact(&mut bytes);
        // The holder ends now if it has not already, and the supervisor waits for nothing else.
        drop(life);
        // SAFETY: `supervisor` is this process's child, not yet collected.
        unsafe { collect(supervisor) };
        read.map_err(|_| io::Error::new(io::ErrorKind::Other, "the process that runs the program ended without a report"))?;
        let (kind, value) = bytes.split_at(std::mem::size_of::<c_int>());
        let value = c_int::from_ne_bytes(value.try_into().expect("a report is two ints"));
        if kind == ENDED.to_ne_bytes() {
            Ok(ExitStatus::from_raw(value))
        } else {
            Err(io::Error::from_raw_os_error(value))
        }
    }

    /// The supervisor's whole life. Ker has more than one thread, so the
    /// supervisor and the two processes it forks call nothing but `fork` and
    /// async-signal-safe functions, and none of them returns to Ker's code.
    /// `fork` runs what was registered with `pthread_atfork`: Ker registers
    /// nothing.
    ///
    /// # Safety
    ///
    /// The caller is a process just forked from Ker. `path` and `argv` are
    /// what `execv` takes, and the four descriptors are the open ends of the
    /// lifeline and of the report pipe.
    unsafe fn supervise(path: *const c_char, argv: *const *const c_char, life_from: c_int, life: c_int, report_from: c_int, report: c_int) -> ! {
        // Only Ker may hold the lifeline's write end.
        close(life);
        close(report_from);
        // A process that ignores SIGCHLD cannot wait for one child while
        // another runs, and Ker ignores it if its caller did.
        let inherited = signal(SIGCHLD, SIG_DFL);

        // The holder comes first: the program is not started without it.
        let holder = fork();
        if holder == 0 {
            close(report);
            let mut byte = 0u8;
            // Returns when the lifeline's write end has closed.
            while read(life_from, (&mut byte as *mut u8).cast(), 1) < 0 && errno() == EINTR {}
            _exit(0);
        }
        if holder < 0 {
            send(report, NOT_STARTED, errno());
            _exit(1);
        }
        close(life_from);

        let program = fork();
        if program == 0 {
            // As `std::process::Command` starts a child: SIGPIPE, which a
            // Rust program ignores, is back to its default, and nothing else
            // about signals differs from what Ker was started with.
            signal(SIGCHLD, inherited);
            signal(SIGPIPE, SIG_DFL);
            execv(path, argv);
            // Ker reads one report: this one, sent before the supervisor
            // sees this process end.
            send(report, NOT_STARTED, errno());
            _exit(127);
        }
        if program < 0 {
            finish(report, NOT_STARTED, errno(), holder);
        }

        let mut status: c_int = 0;
        loop {
            let ended = waitpid(-1, &mut status, 0);
            if ended == program {
                finish(report, ENDED, status, holder);
            }
            if ended == holder {
                kill(program, SIGKILL);
                collect(program);
                _exit(0);
            }
            if ended < 0 && errno() != EINTR {
                _exit(1);
            }
        }
    }

    /// Sends Ker the supervisor's report and exits once the holder is gone,
    /// so that nothing of the run is left when Ker has collected the
    /// supervisor. Ker closes the lifeline when it has a report, which ends a
    /// holder that the signal cannot be sent to.
    ///
    /// # Safety
    ///
    /// The caller is the supervisor; `report` is the open write end of the
    /// report pipe, and `holder` is its child, not yet collected.
    unsafe fn finish(report: c_int, kind: c_int, value: c_int, holder: c_int) -> ! {
        send(report, kind, value);
        kill(holder, SIGKILL);
        collect(holder);
        _exit(0);
    }

    /// Waits for `pid` to end.
    ///
    /// # Safety
    ///
    /// `pid` is a child of this process that it has not collected yet.
    unsafe fn collect(pid: c_int) {
        while waitpid(pid, std::ptr::null_mut(), 0) < 0 && errno() == EINTR {}
    }

    /// Sends the one report this process has to give and lets go of the
    /// pipe: Ker's read ends when no writer is left, report or not. A write
    /// that finds no reader fails and does no more: Ker ignores SIGPIPE.
    ///
    /// # Safety
    ///
    /// `report` is the open write end of the report pipe.
    unsafe fn send(report: c_int, kind: c_int, value: c_int) {
        let message: Report = [kind, value];
        while write(report, message.as_ptr().cast(), std::mem::size_of::<Report>()) < 0 && errno() == EINTR {}
        close(report);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::status;
    use std::ffi::OsString;
    use std::path::Path;
    use std::process::Command;

    /// A program is started and reported as `Command::status` does it. The
    /// last script ends differently if SIGPIPE is still ignored.
    #[test]
    fn status_is_what_command_reports() {
        let sh = Path::new("/bin/sh");
        for script in ["exit 7", "kill -TERM $$", "kill -PIPE $$"] {
            let args = [OsString::from("-c"), OsString::from(script)];
            assert_eq!(status(sh, &args).unwrap(), Command::new(sh).args(&args).status().unwrap(), "{script}");
        }
        let missing = Path::new("/nonexistent/program");
        assert_eq!(status(missing, &[]).unwrap_err().raw_os_error(), Command::new(missing).status().unwrap_err().raw_os_error());
    }
}

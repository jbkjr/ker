//! Runs a program Ker built, for `ker run` or for a native test of `ker
//! test`, and stops it if Ker itself is stopped.
//!
//! Ker waits for the program and reports how it ended. A caller that gives
//! up on Ker (a time limit, a process manager) often stops only the process
//! it started, and may use a signal Ker cannot catch. The program must not
//! run on with nobody waiting for it.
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
//! The program has Ker's own standard streams, or Ker captures its output
//! through two pipes. The helpers let go of the ends of those pipes, so Ker
//! reads to the end of what the program, and whatever the program started,
//! had to write.
//!
//! The supervisor signals only its own children, and only before it has
//! collected them, so a process id it uses cannot have passed to another
//! process. It does not stop what the program itself started. A signal to
//! the whole process group still reaches the program itself, and what the
//! program does with it is the program's business. If the supervisor is
//! killed, by itself or with Ker (a signal to every process named `ker` does
//! that), the program runs on. If Ker ends while a helper is stopped by
//! itself, the program runs on until that helper is continued.

use std::ffi::OsString;
use std::io;
use std::path::Path;
use std::process::{ExitStatus, Output};

/// Runs the file at `program` with `args` on this process's standard
/// streams, waits for it and returns its exit status. Runs in one process
/// take turns.
pub fn status(program: &Path, args: &[OsString]) -> io::Result<ExitStatus> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    return supervised::status(program, args);
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    return std::process::Command::new(program).args(args).status();
}

/// Runs the file at `program` with `args` and an empty standard input, and
/// returns its exit status and everything written to its standard output and
/// error. Its environment is this process's with the changes in `env`: a
/// variable is set to a value, or removed. Runs in one process take turns.
pub fn output(program: &Path, args: &[OsString], env: &[(&str, Option<&str>)]) -> io::Result<Output> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    return supervised::output(program, args, env);
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let mut command = std::process::Command::new(program);
        command.args(args);
        for (name, value) in env {
            match value {
                Some(value) => command.env(name, value),
                None => command.env_remove(name),
            };
        }
        command.output()
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod supervised {
    use std::collections::BTreeMap;
    use std::ffi::{c_void, CString, OsStr, OsString};
    use std::fs::File;
    use std::io::{self, Read};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::raw::{c_char, c_int};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::process::ExitStatusExt;
    use std::path::Path;
    use std::process::{ExitStatus, Output};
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
        fn execve(path: *const c_char, argv: *const *const c_char, envp: *const *const c_char) -> c_int;
        fn dup2(from: c_int, to: c_int) -> c_int;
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

    /// `s`, which is `what` in the error, as the system calls take it.
    fn c_string(what: &str, s: &OsStr) -> io::Result<CString> {
        CString::new(s.as_bytes()).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, format!("{what} holds a NUL byte")))
    }

    /// The null-terminated array `execve` takes. It is valid for as long as
    /// `strings` is.
    fn pointers<'a>(strings: impl IntoIterator<Item = &'a CString>) -> Vec<*const c_char> {
        strings.into_iter().map(|s| s.as_ptr()).chain([std::ptr::null()]).collect()
    }

    /// Ker's environment with `changes` made, as `NAME=value` strings.
    fn environment(changes: &[(&str, Option<&str>)]) -> io::Result<Vec<CString>> {
        let mut vars: BTreeMap<OsString, OsString> = std::env::vars_os().collect();
        for (name, value) in changes {
            match value {
                Some(value) => vars.insert(name.into(), value.into()),
                None => vars.remove(OsStr::new(name)),
            };
        }
        vars.into_iter()
            .map(|(mut entry, value)| {
                entry.push("=");
                entry.push(value);
                c_string("an environment variable", &entry)
            })
            .collect()
    }

    /// Reads both pipes to their ends at the same time, so that a program
    /// that fills one of them is not blocked. Calls `stop` as soon as either
    /// cannot be read, and returns when no read it started is still going.
    fn read_both(out: OwnedFd, err: OwnedFd, stop: impl Fn() + Sync) -> io::Result<(Vec<u8>, Vec<u8>)> {
        let read = |end: OwnedFd| -> io::Result<Vec<u8>> {
            let mut bytes = Vec::new();
            File::from(end).read_to_end(&mut bytes).inspect_err(|_| stop())?;
            Ok(bytes)
        };
        std::thread::scope(|scope| {
            let err = std::thread::Builder::new().spawn_scoped(scope, || read(err)).inspect_err(|_| stop())?;
            let out = read(out);
            let err = err.join().expect("reading a pipe does not panic");
            Ok((out?, err?))
        })
    }

    fn errno() -> c_int {
        io::Error::last_os_error().raw_os_error().unwrap_or(0)
    }

    /// What the program gets from Ker besides its arguments.
    struct Given<'a> {
        /// `/dev/null` as standard input, and a pipe to Ker each as standard
        /// output and error. Otherwise Ker's own three streams.
        captured: bool,
        /// How its environment differs from Ker's.
        env: &'a [(&'a str, Option<&'a str>)],
    }

    pub fn status(program: &Path, args: &[OsString]) -> io::Result<ExitStatus> {
        run(program, args, Given { captured: false, env: &[] }).map(|o| o.status)
    }

    pub fn output(program: &Path, args: &[OsString], env: &[(&str, Option<&str>)]) -> io::Result<Output> {
        run(program, args, Given { captured: true, env })
    }

    /// Runs the program. The output is empty if it is not captured.
    fn run(program: &Path, args: &[OsString], given: Given) -> io::Result<Output> {
        let _turn = ONE_RUN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        // Whatever the forked processes need is made here: they cannot
        // allocate (see `supervise`).
        let path = c_string("an argument", program.as_os_str())?;
        let args = args.iter().map(|a| c_string("an argument", a)).collect::<io::Result<Vec<CString>>>()?;
        let argv = pointers(std::iter::once(&path).chain(&args));
        let env = if given.env.is_empty() { None } else { Some(environment(given.env)?) };
        let envp = env.as_ref().map(pointers);
        let (life_from, life) = pipe_pair()?;
        let (report_from, report) = pipe_pair()?;
        let mut streams: Vec<OwnedFd> = Vec::new();
        let mut capture = None;
        if given.captured {
            let null = File::open("/dev/null")?;
            let (out_from, out) = pipe_pair()?;
            let (err_from, err) = pipe_pair()?;
            streams.extend([null.into(), out, err]);
            capture = Some((out_from, err_from));
        }
        let stream_fds: Vec<c_int> = streams.iter().map(|s| s.as_raw_fd()).collect();
        let capture_fds: Vec<c_int> = capture.iter().flat_map(|(out, err)| [out.as_raw_fd(), err.as_raw_fd()]).collect();
        let start = Start {
            path: path.as_ptr(),
            argv: argv.as_ptr(),
            envp: envp.as_ref().map_or(std::ptr::null(), |e| e.as_ptr()),
            streams: &stream_fds,
            capture: &capture_fds,
            life_from: life_from.as_raw_fd(),
            life: life.as_raw_fd(),
            report_from: report_from.as_raw_fd(),
            report: report.as_raw_fd(),
        };

        // SAFETY: the child calls `supervise`, which does not return; what
        // `start` refers to is valid in its copy of this process's memory.
        let supervisor = unsafe {
            let pid = fork();
            if pid == 0 {
                supervise(&start);
            }
            pid
        };
        if supervisor < 0 {
            return Err(io::Error::last_os_error());
        }
        // Ker keeps the lifeline's write end and the read ends of the others.
        drop(life_from);
        drop(report);
        drop(streams);
        let life = Mutex::new(Some(life));
        let close_lifeline = || drop(life.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).take());
        // A program whose output cannot be read is stopped, not waited for.
        let captured = capture.map_or(Ok(Default::default()), |(out, err)| read_both(out, err, &close_lifeline));
        let mut bytes = [0u8; std::mem::size_of::<Report>()];
        let read = File::from(report_from).read_exact(&mut bytes);
        // The holder ends now if it has not already, and the supervisor waits for nothing else.
        close_lifeline();
        // SAFETY: `supervisor` is this process's child, not yet collected.
        unsafe { collect(supervisor) };
        let (stdout, stderr) = captured?;
        read.map_err(|_| io::Error::new(io::ErrorKind::Other, "the process that runs the program ended without a report"))?;
        let (kind, value) = bytes.split_at(std::mem::size_of::<c_int>());
        let value = c_int::from_ne_bytes(value.try_into().expect("a report is two ints"));
        if kind == ENDED.to_ne_bytes() {
            Ok(Output { status: ExitStatus::from_raw(value), stdout, stderr })
        } else {
            Err(io::Error::from_raw_os_error(value))
        }
    }

    /// What the forked processes work with, all of it made before the fork.
    struct Start<'a> {
        path: *const c_char,
        argv: *const *const c_char,
        /// Null for Ker's own environment.
        envp: *const *const c_char,
        /// What becomes the program's standard input, output and error, in
        /// that order; empty for Ker's own.
        streams: &'a [c_int],
        /// The read ends of the program's output, which only Ker uses.
        capture: &'a [c_int],
        life_from: c_int,
        life: c_int,
        report_from: c_int,
        report: c_int,
    }

    /// The supervisor's whole life. Ker has more than one thread, so the
    /// supervisor and the two processes it forks call nothing but `fork` and
    /// async-signal-safe functions, and none of them returns to Ker's code.
    /// `fork` runs what was registered with `pthread_atfork`: Ker registers
    /// nothing.
    ///
    /// # Safety
    ///
    /// The caller is a process just forked from Ker. `path`, `argv` and
    /// `envp` are what `execve` takes, except that `envp` may be null, and
    /// the descriptors are open.
    unsafe fn supervise(start: &Start) -> ! {
        let &Start { path, argv, envp, streams, capture, life_from, life, report_from, report } = start;
        // Only Ker may hold the lifeline's write end and the read ends.
        close(life);
        close(report_from);
        close_all(capture);
        // A process that ignores SIGCHLD cannot wait for one child while
        // another runs, and Ker ignores it if its caller did.
        let inherited = signal(SIGCHLD, SIG_DFL);

        // The holder comes first: the program is not started without it.
        let holder = fork();
        if holder == 0 {
            close(report);
            close_all(streams);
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
            // No descriptor in `streams` is itself 0, 1 or 2: the Rust
            // runtime opens those when Ker starts, if its caller did not.
            for (to, &from) in (0..).zip(streams) {
                while dup2(from, to) < 0 {
                    if errno() != EINTR {
                        send(report, NOT_STARTED, errno());
                        _exit(127);
                    }
                }
            }
            // As `std::process::Command` starts a child: SIGPIPE, which a
            // Rust program ignores, is back to its default, and nothing else
            // about signals differs from what Ker was started with.
            signal(SIGCHLD, inherited);
            signal(SIGPIPE, SIG_DFL);
            if envp.is_null() {
                execv(path, argv);
            } else {
                execve(path, argv, envp);
            }
            // Ker reads one report: this one, sent before the supervisor
            // sees this process end.
            send(report, NOT_STARTED, errno());
            _exit(127);
        }
        let error = errno();
        // Ker reads the program's output to its end before the report.
        close_all(streams);
        if program < 0 {
            finish(report, NOT_STARTED, error, holder);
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

    /// Closes every descriptor in `fds`.
    ///
    /// # Safety
    ///
    /// The descriptors are open, and this process does not use them again.
    unsafe fn close_all(fds: &[c_int]) {
        for &fd in fds {
            close(fd);
        }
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
    use super::{output, status};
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

    /// A program's output is captured as `Command::output` does it. `cargo
    /// test` sets the variable that is removed. The last script writes more
    /// than a pipe holds to one stream and then to the other.
    #[test]
    fn output_is_what_command_reports() {
        let sh = Path::new("/bin/sh");
        for script in [
            "echo out; echo err >&2; exit 7",
            "kill -TERM $$",
            "cat; echo end of input",
            "echo \"${KER_RUN_CHILD-unset} ${CARGO_MANIFEST_DIR-unset}\"",
            "head -c 204800 /dev/zero; head -c 204800 /dev/zero >&2",
        ] {
            let args = [OsString::from("-c"), OsString::from(script)];
            let ours = output(sh, &args, &[("KER_RUN_CHILD", Some("a b")), ("CARGO_MANIFEST_DIR", None)]).unwrap();
            let theirs = Command::new(sh).args(&args).env("KER_RUN_CHILD", "a b").env_remove("CARGO_MANIFEST_DIR").output().unwrap();
            assert_eq!(ours, theirs, "{script}");
        }
        let missing = Path::new("/nonexistent/program");
        assert_eq!(output(missing, &[], &[]).unwrap_err().raw_os_error(), Command::new(missing).output().unwrap_err().raw_os_error());
    }
}

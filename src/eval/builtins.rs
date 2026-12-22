//! Builtin primitive operations (`str::*`, `array::*`, `dict::*`,
//! `sorted_dict::*`, `math`, `fmt_spec`, numeric ops) and host effect
//! dispatch glue.

use std::cmp::Ordering;
use std::rc::Rc;

use crate::core_ir::{Atom, BuiltinOp, CmpOp, CoreTrait, EffectDef, IrType, NumOp, ScalarKind};
use crate::host::{DirValue, HostEnv, HostIoError, IoKind, CAPS_DENIED_PREFIX};

use super::machine::{Machine, R};
use super::trap::{EvalError, TrapCategory};
use super::value::{compare_checked, show, show_float, Value};

impl<'p, 'h> Machine<'p, 'h> {
    // ---- host effects ---------------------------------------------------

    pub(super) fn check_host_fatal(&self) -> R<()> {
        if let Some((code, msg)) = self.host.fatal_error() {
            return Err(self.trap(TrapCategory::Io, code, msg));
        }
        Ok(())
    }

    pub(super) fn host_op(&mut self, e: &'p EffectDef, op: u32, args: Vec<Value<'p>>, spawn_inherit: Option<Vec<String>>) -> R<Value<'p>> {
        let ename = e.name.rsplit("::").next().unwrap_or(&e.name);
        let oname = e.ops.get(op as usize).map(|o| o.name.as_str()).unwrap_or("?");
        let str_arg = |i: usize| -> Option<Rc<str>> {
            match args.get(i) {
                Some(Value::Str(s)) => Some(s.clone()),
                _ => None,
            }
        };
        let int_arg = |i: usize| -> Option<i64> {
            match args.get(i) {
                Some(Value::Int(n)) => Some(*n),
                _ => None,
            }
        };
        let bad = |m: &Self| m.internal(format!("`{}.{}` received arguments of the wrong type", ename, oname));
        let res = match (ename, oname) {
            ("Stdout", "println") => {
                let s = str_arg(0).ok_or_else(|| bad(self))?;
                self.host.println(&s);
                Ok(Value::Unit)
            }
            ("Stdout", "print") => {
                let s = str_arg(0).ok_or_else(|| bad(self))?;
                self.host.print(&s);
                Ok(Value::Unit)
            }
            ("Stderr", "eprintln") => {
                let s = str_arg(0).ok_or_else(|| bad(self))?;
                self.host.eprint(&format!("{}\n", s));
                Ok(Value::Unit)
            }
            ("Stderr", "eprint") => {
                let s = str_arg(0).ok_or_else(|| bad(self))?;
                self.host.eprint(&s);
                Ok(Value::Unit)
            }
            ("Stdin", "read_line") => match self.host.read_line() {
                Ok(line) => Ok(Value::Str(Rc::from(line))),
                Err(m) => Err(self.trap(TrapCategory::Io, "E_IO", m)),
            },
            ("RuntimeStats", "bench_reset_stats") => {
                self.bench_mark = self.stats;
                self.host.bench_reset_stats();
                Ok(Value::Unit)
            }
            ("RuntimeStats", "bench_report_stats") => {
                let label = str_arg(0).ok_or_else(|| bad(self))?;
                let mut stats = self.stats.since(&self.bench_mark);
                (stats.shared_cells, stats.snapshot_bytes) = self.shared_stats.get();
                self.host.bench_report_stats(&label, &stats);
                Ok(Value::Unit)
            }
            ("ReadFS", "read_file") => {
                let p = str_arg(0).ok_or_else(|| bad(self))?;
                let r = self.unless_denied(&p, |m| format!("ker.caps: {m}"), |h| h.read_file(&p)).map(|s| Value::Str(Rc::from(s)));
                self.io_result(r, &p)
            }
            ("WriteFS", "write_file") => {
                let (p, c) = (str_arg(0).ok_or_else(|| bad(self))?, str_arg(1).ok_or_else(|| bad(self))?);
                let r = self.unless_denied(&p, |m| format!("ker.caps: {m}"), |h| h.write_file(&p, &c)).map(|()| Value::Unit);
                self.io_result(r, &p)
            }
            ("Clock", "now_ms") => Ok(Value::Int(self.host.now_ms())),
            ("Rand", "uniform") => Ok(Value::Float(self.host.uniform())),
            ("Rand", "rand_int") => {
                let (lo, hi) = (int_arg(0).ok_or_else(|| bad(self))?, int_arg(1).ok_or_else(|| bad(self))?);
                if lo > hi {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("rand_int({}, {}): the range is empty (lo > hi).", lo, hi)));
                }
                Ok(Value::Int(self.host.rand_int(lo, hi)))
            }
            // v1.2: the command-line arguments (never the program name).
            ("Args", "args") => {
                let xs: Vec<Value<'p>> = self.host.args().into_iter().map(|a| Value::Str(Rc::from(a))).collect();
                Ok(Value::Array(Rc::new(xs)))
            }
            // v1.2: `Ok(None)` / `Ok(Some(v))` / `Err(IoError)` exactly as the
            // host answers (see `HostEnv::env_var`).
            ("Env", "env_var") => {
                let name = str_arg(0).ok_or_else(|| bad(self))?;
                let r = self.unless_denied(&name, str::to_string, |h| h.env_var(&name));
                let Some(ot) = self.prog.std_type("Option") else { return Err(self.internal("std Option is missing")) };
                let r = r.map(|v| match v {
                    None => Value::Ctor(ot, 0, self.empty.clone()),
                    Some(s) => Value::Ctor(ot, 1, Rc::from(vec![Value::Str(Rc::from(s))])),
                });
                let shown = if name.starts_with(CAPS_DENIED_PREFIX) { String::new() } else { name.to_string() };
                self.io_result(r, &shown)
            }
            // v1.2 `ker.caps` scope checks (synthetic, never handled or
            // recorded; see `crate::pkg::scope`).
            ("CapsScope", "scope_env") => {
                let (spec, name) = (str_arg(0).ok_or_else(|| bad(self))?, str_arg(1).ok_or_else(|| bad(self))?);
                Ok(Value::Str(Rc::from(self.host.check_env_scope(&spec, &name))))
            }
            ("CapsScope", "scope_dial") => {
                let (spec, host) = (str_arg(0).ok_or_else(|| bad(self))?, str_arg(1).ok_or_else(|| bad(self))?);
                Ok(Value::Str(Rc::from(self.host.check_dial_scope(&spec, &host))))
            }
            ("CapsScope", "scope_spawn") => {
                let spec = str_arg(0).ok_or_else(|| bad(self))?;
                self.spawn_inherit = crate::host::caps_scope_spawn(&spec);
                Ok(Value::Unit)
            }
            // Wave 6A (DB-1): the dynamic scope (`crate::pkg::scope`).
            ("CapsScope", "scope_enter") => {
                let spec = str_arg(0).ok_or_else(|| bad(self))?;
                let token = self.caps_scope.enter(spec);
                Ok(Value::Str(Rc::from(token.to_string())))
            }
            ("CapsScope", "scope_leave") => {
                let token = str_arg(0).and_then(|t| t.parse().ok()).ok_or_else(|| bad(self))?;
                self.caps_scope.leave(token);
                Ok(Value::Unit)
            }
            ("CapsScope", "scope_path") => {
                let (table, mode, path) = (str_arg(0).ok_or_else(|| bad(self))?, str_arg(1).ok_or_else(|| bad(self))?, str_arg(2).ok_or_else(|| bad(self))?);
                // One probe per active restricted package, as the static
                // probes of an instrumented site (a refused path stays
                // refused).
                let mut cur = path.to_string();
                for pkg in self.caps_scope.packages() {
                    let Some(entry) = crate::host::caps_table_entry(&table, pkg) else { continue };
                    let dirs = entry.split_once('\u{1}').map_or("", |(_, d)| d);
                    let spec = format!("{}\u{1}{}\u{1}{}", pkg, mode, dirs);
                    cur = self.host.check_path_scope(&spec, &cur);
                }
                Ok(Value::Str(Rc::from(cur)))
            }
            ("CapsScope", "scope_view") => {
                let table = str_arg(0).ok_or_else(|| bad(self))?;
                Ok(Value::Str(Rc::from(crate::host::caps_scope_view(&self.caps_scope.packages(), &table))))
            }
            ("CapsScope", "scope_probe") => {
                let (spec, path) = (str_arg(0).ok_or_else(|| bad(self))?, str_arg(1).ok_or_else(|| bad(self))?);
                Ok(Value::Str(Rc::from(self.host.check_path_scope(&spec, &path))))
            }
            ("Net", _) => {
                use crate::json::Json;
                let jargs: Vec<Json> = args
                    .iter()
                    .map(|v| match v {
                        Value::Str(s) => Json::Str(s.to_string()),
                        Value::Int(n) => Json::Int(*n),
                        Value::Bool(b) => Json::Bool(*b),
                        Value::Bytes(b) => Json::Str(crate::host::bytes_hex(b)),
                        _ => Json::Null,
                    })
                    .collect();
                // `net_connect`, `net_listen` and `net_dial` name the host first.
                let host = str_arg(0).unwrap_or_else(|| Rc::from(""));
                let r = self.unless_denied(&host, |m| format!("E_NET_DENIED: ker.caps: {m}"), |h| h.net(oname, &jargs));
                match oname {
                    "net_port" => Ok(Value::Int(r.ok().and_then(|j| j.as_i64()).unwrap_or(-1))),
                    "net_close" => Ok(Value::Unit),
                    "net_read" => self.io_result(r.map(|j| Value::Str(Rc::from(j.as_str().unwrap_or("")))), ""),
                    "net_read_bytes" => {
                        let r = r.and_then(|j| {
                            crate::host::hex_bytes(j.as_str().unwrap_or("x"))
                                .map(|b| Value::Bytes(Rc::from(b)))
                                .ok_or_else(|| HostIoError { kind: IoKind::Other, message: "E_NET_IO: malformed byte reply".into() })
                        });
                        self.io_result(r, "")
                    }
                    "net_write_bytes" => self.io_result(r.map(|j| Value::Int(j.as_i64().unwrap_or(-1))), ""),
                    _ => {
                        let shown = if host.starts_with(CAPS_DENIED_PREFIX) { "" } else { &host };
                        self.io_result(r.map(|j| Value::Int(j.as_i64().unwrap_or(-1))), shown)
                    }
                }
            }
            ("Process", "spawn") => self.process_spawn(e, op, &args, spawn_inherit),
            _ => Err(self.trap(TrapCategory::UnhandledEffect, "E_UNHANDLED_EFFECT", format!("the runtime does not provide `{}.{}`", e.name, oname))),
        };
        self.check_host_fatal()?;
        res
    }

    /// `std::process` `Process.spawn(spec, timeout_ms)` on the host: the
    /// spec struct (`program`, `args`, `env`, `clear_env`, `cwd`, `stdin`)
    /// as JSON, plus `inherit` for a restricted package's spawn, the reply
    /// as `Result[ProcessOutput, ProcessError]` (types read off the
    /// operation's declared result).
    fn process_spawn(&mut self, e: &'p EffectDef, op: u32, args: &[Value<'p>], inherit: Option<Vec<String>>) -> R<Value<'p>> {
        use crate::json::Json;
        let bad = |m: &Self| m.internal("`Process.spawn` received arguments of the wrong type");
        let ret = e.ops.get(op as usize).map(|o| &o.ret);
        let Some(IrType::Adt(rt, targs)) = ret else { return Err(bad(self)) };
        let (Some(IrType::Adt(out_t, _)), Some(IrType::Adt(err_t, _))) = (targs.first(), targs.get(1)) else { return Err(bad(self)) };
        let Some(Value::Ctor(_, _, f)) = args.first() else { return Err(bad(self)) };
        let s = |v: &Value| match v {
            Value::Str(s) => Json::Str(s.to_string()),
            _ => Json::Null,
        };
        let strs = |v: &Value| match v {
            Value::Array(xs) => Json::Array(xs.iter().map(s).collect()),
            _ => Json::Array(vec![]),
        };
        let env = match f.get(2) {
            Some(Value::Array(xs)) => Json::Array(
                xs.iter()
                    .map(|kv| match kv {
                        Value::Tuple(p) if p.len() == 2 => Json::Array(vec![s(&p[0]), s(&p[1])]),
                        _ => Json::Null,
                    })
                    .collect(),
            ),
            _ => Json::Array(vec![]),
        };
        let cwd = match f.get(4) {
            Some(Value::Ctor(_, _, inner)) if !inner.is_empty() => s(&inner[0]),
            _ => Json::Null,
        };
        let mut req = Json::obj()
            .with("program", f.first().map(s).unwrap_or(Json::Null))
            .with("args", f.get(1).map(strs).unwrap_or(Json::Array(vec![])))
            .with("env", env)
            .with("clear_env", Json::Bool(matches!(f.get(3), Some(Value::Bool(true)))))
            .with("cwd", cwd)
            .with("stdin", f.get(5).map(s).unwrap_or(Json::Str(String::new())))
            .with("timeout_ms", Json::Int(match args.get(1) {
                Some(Value::Int(n)) => *n,
                _ => 0,
            }));
        if let Some(names) = inherit {
            req = req.with("inherit", Json::Array(names.into_iter().map(Json::Str).collect()));
        }
        let (rt, out_t, err_t) = (*rt, *out_t, *err_t);
        Ok(match self.host.process(&req) {
            Ok(j) => {
                let st = Value::Int(j.get("status").and_then(Json::as_i64).unwrap_or(-1));
                let so = Value::Str(Rc::from(j.get("stdout").and_then(Json::as_str).unwrap_or("")));
                let se = Value::Str(Rc::from(j.get("stderr").and_then(Json::as_str).unwrap_or("")));
                Value::Ctor(rt, 0, Rc::from(vec![Value::Ctor(out_t, 0, Rc::from(vec![st, so, se]))]))
            }
            Err(he) => {
                let (code, msg) = match he.message.split_once(": ") {
                    Some((c, m)) if c.starts_with("E_") => (c.to_string(), m.to_string()),
                    _ => ("E_PROCESS_SPAWN".to_string(), he.message.clone()),
                };
                let pe = Value::Ctor(err_t, 0, Rc::from(vec![Value::Str(Rc::from(code)), Value::Str(Rc::from(msg))]));
                Value::Ctor(rt, 1, Rc::from(vec![pe]))
            }
        })
    }

    // ---- builtins -------------------------------------------------------

    fn int(&self, v: &Value) -> R<i64> {
        match v {
            Value::Int(n) => Ok(*n),
            _ => Err(self.internal("expected an Int")),
        }
    }

    fn float(&self, v: &Value) -> R<f64> {
        match v {
            Value::Float(x) => Ok(*x),
            _ => Err(self.internal("expected a Float")),
        }
    }

    fn string(&self, v: &Value) -> R<Rc<str>> {
        match v {
            Value::Str(s) => Ok(s.clone()),
            _ => Err(self.internal("expected a String")),
        }
    }

    fn array(&self, v: Value<'p>) -> R<Rc<Vec<Value<'p>>>> {
        // `Value` has a `Drop` impl: take the `Rc` by cloning it and
        // dropping `v` at once (the count, and so in-place updates, stay).
        let a = match &v {
            Value::Array(a) => a.clone(),
            _ => return Err(self.internal("expected an Array")),
        };
        drop(v);
        Ok(a)
    }

    fn checked(&self, r: Option<i64>, what: impl FnOnce() -> String) -> R<Value<'p>> {
        match r {
            Some(n) => Ok(Value::Int(n)),
            None => Err(self.trap(TrapCategory::Arithmetic, "E_TRAP_OVERFLOW", format!("Integer overflow: {} does not fit in a 64-bit Int.", what()))),
        }
    }

    fn div_zero(&self, what: String) -> EvalError {
        self.trap(TrapCategory::Arithmetic, "E_TRAP_DIV_ZERO", format!("Division by zero: {}.", what))
    }

    fn index(&self, i: i64, len: usize, what: &str) -> R<usize> {
        if i < 0 || i as u64 >= len as u64 {
            Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("{}: index {} is out of bounds for length {}.", what, i, len)))
        } else {
            Ok(i as usize)
        }
    }

    fn shift(&self, n: i64, what: &str) -> R<u32> {
        if (0..64).contains(&n) {
            Ok(n as u32)
        } else {
            Err(self.trap(TrapCategory::Bounds, "E_TRAP_SHIFT", format!("{}: shift amount {} is outside 0..64.", what, n)))
        }
    }

    pub(super) fn option(&self, v: Option<Value<'p>>) -> R<Value<'p>> {
        let Some(ty) = self.option_ty else { return Err(self.internal("std Option is missing")) };
        Ok(match v {
            Some(v) => Value::Ctor(ty, 1, Rc::from(vec![v])),
            None => Value::Ctor(ty, 0, self.empty.clone()),
        })
    }

    fn comparison(cmp: CmpOp, o: Option<Ordering>) -> Value<'p> {
        Value::Bool(match cmp {
            CmpOp::Eq => o == Some(Ordering::Equal),
            CmpOp::Ne => o != Some(Ordering::Equal),
            CmpOp::Lt => o == Some(Ordering::Less),
            CmpOp::Le => matches!(o, Some(Ordering::Less | Ordering::Equal)),
            CmpOp::Gt => o == Some(Ordering::Greater),
            CmpOp::Ge => matches!(o, Some(Ordering::Greater | Ordering::Equal)),
        })
    }

    pub(super) fn int_binary(&self, op: BuiltinOp, x: i64, y: i64) -> R<Option<Value<'p>>> {
        use BuiltinOp::*;
        Ok(Some(match op {
            Compare(cmp) => Self::comparison(cmp, Some(x.cmp(&y))),
            IntAdd => self.checked(x.checked_add(y), || format!("{} + {}", x, y))?,
            IntSub => self.checked(x.checked_sub(y), || format!("{} - {}", x, y))?,
            IntMul => self.checked(x.checked_mul(y), || format!("{} * {}", x, y))?,
            IntQuot => {
                if y == 0 {
                    return Err(self.div_zero(format!("int::quot({}, 0)", x)));
                }
                self.checked(x.checked_div(y), || format!("int::quot({}, {})", x, y))?
            }
            IntRem => {
                if y == 0 {
                    return Err(self.div_zero(format!("int::rem({}, 0)", x)));
                }
                Value::Int(x.wrapping_rem(y))
            }
            WrappingAdd => Value::Int(x.wrapping_add(y)),
            WrappingSub => Value::Int(x.wrapping_sub(y)),
            WrappingMul => Value::Int(x.wrapping_mul(y)),
            BitXor => Value::Int(x ^ y),
            BitAnd => Value::Int(x & y),
            BitShr => {
                let n = self.shift(y, "bit_shr")?;
                Value::Int(((x as u64) >> n) as i64)
            }
            BitShl => {
                let n = self.shift(y, "bit_shl")?;
                Value::Int(((x as u64) << n) as i64)
            }
            _ => return Ok(None),
        }))
    }

    pub(super) fn builtin(&mut self, op: BuiltinOp, args: &'p [Atom], arg_types: &'p [IrType], mv: Option<&[u32]>) -> R<Value<'p>> {
        use BuiltinOp::*;
        let ty0 = arg_types.first();
        let mut operands: [Value<'p>; 3] = Default::default();
        for (i, x) in args.iter().enumerate().take(3) {
            operands[i] = self.arg(x, mv);
        }
        let [a, b, c] = operands;
        if self.tracer.is_some() {
            // Both plain and formatted interpolation can render nested
            // values. A branch on that text would get frozen at trace time.
            if matches!(op, Show | FormatSpec) && super::trace::has_traced(&a) {
                return Err(self.ad_unsupported("a traced value cannot be formatted with `show` or string interpolation".into()));
            }
            // rc2 (Neon B4): a structural comparison reads a differentiated
            // value at any depth (`(x, 0.0) < (1.0, 0.0)`, `[x] == [0.0]`):
            // data-dependent control flow the derivative cannot follow.
            if matches!(op, Compare(_) | TotalCmp) && (super::trace::has_traced(&a) || super::trace::has_traced(&b)) {
                let what = match op {
                    Compare(c) => c.as_str().to_string(),
                    _ => "compare".to_string(),
                };
                return Err(self.ad_unsupported(format!("`{}` compares a differentiated value: data-dependent control flow cannot be differentiated", what)));
            }
            // v0.8-final (Fable B1): the array reductions read their
            // elements as plain Floats; over differentiated elements they
            // would fail with an internal error.
            if matches!(op, Sum | Dot | Scale) && (super::trace::has_traced(&a) || super::trace::has_traced(&b)) {
                let what = match op {
                    Sum => "sum",
                    Dot => "dot",
                    _ => "scale",
                };
                return Err(self.ad_unsupported(format!(
                    "array `{what}` over differentiated values cannot be differentiated: build a tensor with `tensor::from_array` and use the `tensor::` reductions"
                )));
            }
            // rc2 (Neon H3 / Fable H2): building an array of differentiated
            // values (a comprehension, `reduce_sum(for ...)`) just stores
            // them; `tensor::from_array` turns them into graph nodes.
            let stores = matches!(op, ArrayPush | ArraySet);
            if !stores && (matches!(a, Value::Traced(_)) || matches!(b, Value::Traced(_))) {
                return self.trace_scalar_op(op, a, b);
            }
        }
        Ok(match op {
            // v1.2: foreign code runs only natively (`ker run` routes a
            // program that reaches an extern there before it starts).
            FfiCall(_) | FfiOutAlloc | FfiIsNull | FfiClose => {
                let _ = (a, b, c);
                return Err(self.trap(TrapCategory::Internal, "E_EVAL_FOREIGN", "foreign (extern \"C\") code cannot run on the reference evaluator; run the program natively"));
            }
            DeviceOpen | DeviceClose | DeviceTakeHandle | DeviceTakeErr | DeviceTakeTensor | DeviceTakeOutputs | DeviceUpload | DeviceDownload | DeviceSync | DeviceInfo | DeviceKernel | DeviceCompile | DeviceRun | DeviceTakeDev => {
                return self.device_builtin(op, a, b, c);
            }
            Tensor(t) => {
                let _ = c;
                return self.tensor_builtin(t, args, mv);
            }
            FloatSameBits => Value::Bool(self.float(&a)?.to_bits() == self.float(&b)?.to_bits()),
            AdStopGradient => a,
            AdGrad | AdValueAndGrad | AdJvp | AdVjp => return Err(self.internal("an `ad::` transform reached the evaluator untransformed")),
            IntNeg => {
                let x = self.int(&a)?;
                self.checked(x.checked_neg(), || format!("-({})", x))?
            }
            IntAdd | IntSub | IntMul | IntQuot | IntRem | WrappingAdd | WrappingSub | WrappingMul | BitXor | BitAnd | BitShr | BitShl => {
                self.int_binary(op, self.int(&a)?, self.int(&b)?)?
                    .ok_or_else(|| self.internal("expected binary integer op"))?
            }
            FloatAdd => Value::Float(self.float(&a)? + self.float(&b)?),
            FloatSub => Value::Float(self.float(&a)? - self.float(&b)?),
            FloatMul => Value::Float(self.float(&a)? * self.float(&b)?),
            FloatDiv => Value::Float(self.float(&a)? / self.float(&b)?),
            FloatNeg => Value::Float(-self.float(&a)?),
            Sqrt => Value::Float(self.float(&a)?.sqrt()),
            Exp => Value::Float(self.float(&a)?.exp()),
            Log => Value::Float(self.float(&a)?.ln()),
            ToFloat => Value::Float(self.int(&a)? as f64),
            ToInt => {
                let x = self.float(&a)?;
                let t = x.trunc();
                if t.is_nan() || !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&t) {
                    return Err(self.trap(TrapCategory::Conversion, "E_TRAP_CONVERSION", format!("to_int({}): the value is NaN or outside the Int range.", show_float(x))));
                }
                Value::Int(t as i64)
            }
            Approx => {
                let (x, y, tol) = (self.float(&a)?, self.float(&b)?, self.float(&c)?);
                Value::Bool((x - y).abs() <= tol)
            }
            Compare(cmp) => {
                let o = if self.core.is_empty() {
                    compare_checked(&a, &b, false).map_err(|_| self.too_deep())?
                } else {
                    let hook = if matches!(cmp, CmpOp::Eq | CmpOp::Ne) { CoreTrait::Eq } else { CoreTrait::Ord };
                    Some(self.cmp_hooked(&a, &b, hook, ty0)?)
                };
                Self::comparison(cmp, o)
            }
            TotalCmp => {
                let o = self.cmp_hooked(&a, &b, CoreTrait::Ord, ty0)?;
                let Some(ty) = self.ordering_ty else { return Err(self.internal("std Ordering is missing")) };
                let tag = match o {
                    Ordering::Less => 0,
                    Ordering::Equal => 1,
                    Ordering::Greater => 2,
                };
                Value::Ctor(ty, tag, self.empty.clone())
            }
            Show if !self.core.is_empty() => {
                let v = self.shown(&a, ty0)?;
                Value::Str(Rc::from(show(self.prog, &v)))
            }
            Show => Value::Str(Rc::from(show(self.prog, &a))),
            StrConcat => {
                let (x, y) = (self.string(&a)?, self.string(&b)?);
                let mut s = String::with_capacity(x.len() + y.len());
                s.push_str(&x);
                s.push_str(&y);
                Value::Str(Rc::from(s))
            }
            StrStartsWith => Value::Bool(self.string(&a)?.starts_with(&*self.string(&b)?)),
            StrEndsWith => Value::Bool(self.string(&a)?.ends_with(&*self.string(&b)?)),
            StrContains => Value::Bool(self.string(&a)?.contains(&*self.string(&b)?)),
            StrTrim => Value::Str(Rc::from(self.string(&a)?.trim())),
            BytesFromArray => {
                let xs = self.array(a)?;
                let mut out = Vec::with_capacity(xs.len());
                for x in xs.iter() {
                    out.push((self.int(x)? & 0xff) as u8);
                }
                Value::Bytes(Rc::from(out))
            }
            BytesGet => {
                let Value::Bytes(bytes) = &a else { return Err(self.internal("expected Bytes")) };
                let byte = usize::try_from(self.int(&b)?).ok().and_then(|i| bytes.get(i));
                Value::Int(byte.map_or(-1, |&v| i64::from(v)))
            }
            BytesSlice => {
                let Value::Bytes(bytes) = &a else { return Err(self.internal("expected Bytes")) };
                let start = self.int(&b)?;
                let len = self.int(&c)?;
                let span = usize::try_from(start).ok().zip(usize::try_from(len).ok())
                    .and_then(|(start, len)| start.checked_add(len).and_then(|end| bytes.get(start..end)));
                Value::Bytes(Rc::from(span.unwrap_or_default()))
            }
            BytesToArray => match &a {
                Value::Bytes(b) => Value::Array(Rc::new(b.iter().map(|x| Value::Int(*x as i64)).collect())),
                _ => return Err(self.internal("expected Bytes")),
            },
            BytesFromStr => Value::Bytes(Rc::from(self.string(&a)?.as_bytes())),
            BytesIsUtf8 => match &a {
                Value::Bytes(b) => Value::Bool(std::str::from_utf8(b).is_ok()),
                _ => return Err(self.internal("expected Bytes")),
            },
            BytesToStr => match &a {
                Value::Bytes(b) => Value::Str(Rc::from(String::from_utf8_lossy(b).as_ref())),
                _ => return Err(self.internal("expected Bytes")),
            },
            StrFromCodepoint => {
                let n = self.int(&a)?;
                let c = u32::try_from(n).ok().and_then(char::from_u32);
                Value::Str(Rc::from(c.map(String::from).unwrap_or_default()))
            }
            Panic => {
                let m = self.string(&a)?;
                return Err(self.trap(TrapCategory::Panic, "E_TRAP_PANIC", m.to_string()));
            }
            BoundsTrap => {
                let m = self.string(&a)?;
                return Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", m.to_string()));
            }
            IsolateRun => {
                let r = self.isolate_call(&a)?;
                let Some(rt) = self.prog.std_type("Result") else { return Err(self.internal("std Result is missing")) };
                match r {
                    Ok(v) => Value::Ctor(rt, 0, Rc::from(vec![v])),
                    Err((cat, msg)) => {
                        let info = Value::Tuple(Rc::from(vec![Value::Str(Rc::from(cat)), Value::Str(Rc::from(msg))]));
                        Value::Ctor(rt, 1, Rc::from(vec![info]))
                    }
                }
            }
            TaskScope => {
                self.task_scope = self.task_scope.checked_add(1).ok_or_else(|| self.internal("task scope exhausted"))?;
                Value::Int(self.task_scope)
            }
            SharedNew => Value::Shared(
                Some(a)
                    .filter(|v| !self.thread_bound(v))
                    .and_then(|v| super::value::SharedValue::new(v, self.shared_stats.clone()))
                    .ok_or_else(|| self.trap(TrapCategory::Internal, "E_TRAP_SHARED", "shared::new: the value cannot be shared"))?,
            ),
            SharedRead | SharedSwap => {
                let Value::Shared(cell) = &a else { return Err(self.internal("shared: not a cell handle")) };
                if op == SharedRead {
                    cell.read()
                } else if self.thread_bound(&b) {
                    return Err(self.trap(TrapCategory::Internal, "E_TRAP_SHARED", "shared::swap: the value cannot be shared"));
                } else {
                    cell.swap(b).ok_or_else(|| self.trap(TrapCategory::Internal, "E_TRAP_SHARED", "shared::swap: the value refers back to this cell, so storing it would make a cycle"))?
                }
            }
            StrSplit => {
                let (s, sep) = (self.string(&a)?, self.string(&b)?);
                if sep.is_empty() {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_EMPTY_SEPARATOR", "str::split: the separator is empty."));
                }
                self.stats.allocs += 1;
                Value::Array(Rc::new(s.split(&*sep).map(|p| Value::Str(Rc::from(p))).collect()))
            }
            StrJoin => {
                let xs = self.array(a)?;
                let sep = self.string(&b)?;
                let mut parts = Vec::with_capacity(xs.len());
                for x in xs.iter() {
                    parts.push(self.string(x)?);
                }
                Value::Str(Rc::from(parts.iter().map(|p| &**p).collect::<Vec<&str>>().join(&*sep)))
            }
            ParseInt => {
                let s = self.string(&a)?;
                self.option(s.trim().parse::<i64>().ok().map(Value::Int))?
            }
            ParseFloat => {
                let s = self.string(&a)?;
                self.option(s.trim().parse::<f64>().ok().map(Value::Float))?
            }
            StrSlice => {
                let s = self.string(&a)?;
                let (start, end) = (self.int(&b)?, self.int(&c)?);
                let n = s.chars().count() as i64;
                if start < 0 || end < start || end > n {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("str::slice: range [{}, {}) is out of bounds for a string of {} characters.", start, end, n)));
                }
                let byte = |ci: i64| s.char_indices().nth(ci as usize).map(|(b, _)| b).unwrap_or(s.len());
                let (bs, be) = (byte(start), byte(end));
                Value::Str(Rc::from(&s[bs..be]))
            }
            ArrayConcat => {
                let x = self.array(a)?;
                let y = self.array(b)?;
                let mut v = Rc::try_unwrap(x).unwrap_or_else(|rc| (*rc).clone());
                v.extend(y.iter().cloned());
                self.stats.allocs += 1;
                Value::Array(Rc::new(v))
            }
            ArrayLen => Value::Int(self.array(a)?.len() as i64),
            ArrayGet => {
                let arr = self.array(a)?;
                let i = self.index(self.int(&b)?, arr.len(), "array access")?;
                arr[i].clone()
            }
            ArraySet => {
                let mut arr = self.array(a)?;
                let i = self.index(self.int(&b)?, arr.len(), "set")?;
                Rc::make_mut(&mut arr)[i] = c;
                Value::Array(arr)
            }
            ArrayPush => {
                let mut arr = self.array(a)?;
                Rc::make_mut(&mut arr).push(b);
                Value::Array(arr)
            }
            Range => {
                let (lo, hi) = (self.int(&a)?, self.int(&b)?);
                let len = (hi as i128 - lo as i128).max(0);
                if len > (1 << 28) {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("range({}, {}) would have {} elements (the limit is 2^28).", lo, hi, len)));
                }
                self.stats.allocs += 1;
                Value::Array(Rc::new((lo..hi.max(lo)).map(Value::Int).collect()))
            }
            Sum => {
                let arr = self.array(a)?;
                let mut s = 0.0;
                for x in arr.iter() {
                    s += self.float(x)?;
                }
                Value::Float(s)
            }
            Dot => {
                let (x, y) = (self.array(a)?, self.array(b)?);
                if x.len() != y.len() {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("dot: the arrays have different lengths ({} and {}).", x.len(), y.len())));
                }
                let mut s = 0.0;
                for (p, q) in x.iter().zip(y.iter()) {
                    s += self.float(p)? * self.float(q)?;
                }
                Value::Float(s)
            }
            Scale => {
                let k = self.float(&a)?;
                let arr = self.array(b)?;
                let mut out = Vec::with_capacity(arr.len());
                for x in arr.iter() {
                    out.push(Value::Float(k * self.float(x)?));
                }
                self.stats.allocs += 1;
                Value::Array(Rc::new(out))
            }
            Num(op, kind) => self.num(op, kind, a, b)?,
            StrByteLen => match &a {
                // v1.2: `len(b)` on `Bytes` (the `Len` instance lowers like `String`'s).
                Value::Bytes(b) => Value::Int(b.len() as i64),
                _ => Value::Int(self.string(&a)?.len() as i64),
            },
            StrCharLen => Value::Int(self.string(&a)?.chars().count() as i64),
            StrChars => {
                let s = self.string(&a)?;
                self.stats.allocs += 1;
                Value::Array(Rc::new(s.chars().map(|c| Value::Str(Rc::from(c.to_string()))).collect()))
            }
            FormatSpec => {
                let spec = self.string(&b)?;
                let shown;
                let fv = match &a {
                    Value::Int(n) => crate::fmt_spec::FmtVal::Int(*n),
                    Value::U64(n) => crate::fmt_spec::FmtVal::UInt(*n),
                    Value::Float(x) => crate::fmt_spec::FmtVal::Float(*x),
                    Value::F32(x) => crate::fmt_spec::FmtVal::Float(*x as f64),
                    Value::Bool(b) => crate::fmt_spec::FmtVal::Bool(*b),
                    Value::Str(s) => crate::fmt_spec::FmtVal::Str(s),
                    other => {
                        let s = self.shown(other, ty0)?;
                        shown = self.string(&s)?.to_string();
                        crate::fmt_spec::FmtVal::Str(&shown)
                    }
                };
                match crate::fmt_spec::format_value(fv, &spec) {
                    Ok(s) => Value::Str(Rc::from(s)),
                    Err(m) => return Err(self.trap(TrapCategory::Conversion, "E_FORMAT_SPEC", m)),
                }
            }
            DebugTrace => {
                let label = self.string(&a)?;
                let shown = if self.core.is_empty() { b.clone() } else { self.shown(&b, arg_types.get(1))? };
                let line = format!("[debug_trace] {}: {}\n", label, show(self.prog, &shown));
                self.host.eprint(&line);
                self.check_host_fatal()?;
                b
            }
            OpenReadDir | OpenWriteDir => {
                let path = self.string(&a)?;
                let denied = |m: &str| format!("cannot open directory: ker.caps: {m}");
                let r = if op == OpenReadDir {
                    self.unless_denied(&path, denied, |h| h.open_read_dir(&path)).map(|h| Value::Dir(DirValue::Read(h)))
                } else {
                    self.unless_denied(&path, denied, |h| h.open_write_dir(&path)).map(|h| Value::Dir(DirValue::Write(h)))
                };
                self.check_host_fatal()?;
                // `Err(IoError)` on failure: the lowering throws it.
                self.io_result(r, &path)?
            }
            FloorMod => {
                let (x, y) = (self.int(&a)?, self.int(&b)?);
                if y == 0 {
                    return Err(self.div_zero(format!("{} % 0", x)));
                }
                let r = x.wrapping_rem(y);
                Value::Int(if r != 0 && ((r < 0) != (y < 0)) { r + y } else { r })
            }
        })
    }

    /// Fixed-width scalar arithmetic: checked ops trap outside the type's
    /// range (`E_TRAP_OVERFLOW`); `wrapping_*` wrap; `checked_*` return an
    /// `Option`; `saturating_*` clamp.
    fn num(&self, op: NumOp, kind: ScalarKind, a: Value<'p>, b: Value<'p>) -> R<Value<'p>> {
        if kind.is_float() {
            if kind == ScalarKind::F32 && op == NumOp::FromInt {
                return match &a {
                    Value::Int(n) => Ok(Value::F32(*n as f32)),
                    Value::Float(x) => Ok(Value::F32(*x as f32)),
                    Value::F32(x) => Ok(Value::F32(*x)),
                    _ => Err(self.internal("expected a float")),
                };
            }
            let f = |v: &Value| -> R<f64> {
                match v {
                    Value::Float(x) => Ok(*x),
                    Value::F32(x) => Ok(*x as f64),
                    Value::Int(n) => Ok(*n as f64),
                    _ => Err(self.internal("expected a float")),
                }
            };
            let r = match op {
                NumOp::FromInt => f(&a)?,
                NumOp::FromFloat => f(&a)?,
                NumOp::Neg => -f(&a)?,
                NumOp::Sqrt => f(&a)?.sqrt(),
                NumOp::Exp => f(&a)?.exp(),
                NumOp::Log => f(&a)?.ln(),
                NumOp::Add | NumOp::WrappingAdd | NumOp::SaturatingAdd => f(&a)? + f(&b)?,
                NumOp::Sub | NumOp::WrappingSub | NumOp::SaturatingSub => f(&a)? - f(&b)?,
                NumOp::Mul | NumOp::WrappingMul | NumOp::SaturatingMul => f(&a)? * f(&b)?,
                NumOp::Div => f(&a)? / f(&b)?,
                NumOp::CheckedAdd | NumOp::CheckedSub | NumOp::CheckedMul => return Err(self.internal("checked arithmetic on a float")),
            };
            return Ok(if kind == ScalarKind::F32 { Value::F32(r as f32) } else { Value::Float(r) });
        }
        let i = |v: &Value| -> R<i128> {
            match v {
                Value::Int(n) => Ok(*n as i128),
                Value::U64(n) => Ok(*n as i128),
                Value::Float(x) if x.fract() == 0.0 => Ok(*x as i128),
                _ => Err(self.internal("expected an integer")),
            }
        };
        let (lo, hi) = kind.int_range();
        let width: u32 = match kind {
            ScalarKind::I8 | ScalarKind::U8 => 8,
            ScalarKind::I16 | ScalarKind::U16 => 16,
            ScalarKind::I32 | ScalarKind::U32 => 32,
            _ => 64,
        };
        let signed = lo < 0;
        let wrap = |r: i128| -> i128 {
            let m = 1i128 << width;
            let mut x = r.rem_euclid(m);
            if signed && x > hi {
                x -= m;
            }
            x
        };
        let make = |r: i128| -> Value<'p> {
            if kind == ScalarKind::U64 {
                Value::U64(r as u64)
            } else {
                Value::Int(r as i64)
            }
        };
        let exact = |r: Option<i128>, what: &str| -> R<Value<'p>> {
            match r {
                Some(r) if r >= lo && r <= hi => Ok(make(r)),
                _ => Err(self.trap(TrapCategory::Arithmetic, "E_TRAP_OVERFLOW", format!("Integer overflow: {} does not fit in {}.", what, kind.name()))),
            }
        };
        match op {
            NumOp::FromFloat => {
                // Neon M6: as native `kt_<T>_from_f64`, a non-finite or
                // non-integral `Float` is a conversion trap, then the range.
                let x = match &a {
                    Value::Float(x) => *x,
                    Value::F32(x) => *x as f64,
                    _ => {
                        let n = i(&a)?;
                        return exact(Some(n), &n.to_string());
                    }
                };
                if !x.is_finite() || x.trunc() != x {
                    return Err(self.trap(TrapCategory::Conversion, "E_TRAP_CONVERSION", format!("{}: the value {} is not an integer.", kind.name(), show_float(x))));
                }
                // Exact in i128 for every finite integral f64 in range.
                let n = if x.abs() < 1e38 { Some(x as i128) } else { None };
                exact(n, &show_float(x))
            }
            NumOp::FromInt => {
                let x = i(&a)?;
                exact(Some(x), &x.to_string())
            }
            NumOp::Neg => {
                let x = i(&a)?;
                exact(Some(-x), &format!("-({})", x))
            }
            NumOp::Add | NumOp::Sub | NumOp::Mul | NumOp::Div => {
                let (x, y) = (i(&a)?, i(&b)?);
                let (r, sym) = match op {
                    NumOp::Add => (x.checked_add(y), "+"),
                    NumOp::Sub => (x.checked_sub(y), "-"),
                    NumOp::Mul => (x.checked_mul(y), "*"),
                    _ => {
                        if y == 0 {
                            return Err(self.div_zero(format!("{} / 0", x)));
                        }
                        (x.checked_div(y), "/")
                    }
                };
                exact(r, &format!("{} {} {}", x, sym, y))
            }
            NumOp::WrappingAdd => Ok(make(wrap(i(&a)? + i(&b)?))),
            NumOp::WrappingSub => Ok(make(wrap(i(&a)? - i(&b)?))),
            NumOp::WrappingMul => Ok(make(wrap(i(&a)?.wrapping_mul(i(&b)?)))),
            NumOp::CheckedAdd | NumOp::CheckedSub | NumOp::CheckedMul => {
                let (x, y) = (i(&a)?, i(&b)?);
                let r = match op {
                    NumOp::CheckedAdd => x.checked_add(y),
                    NumOp::CheckedSub => x.checked_sub(y),
                    _ => x.checked_mul(y),
                };
                self.option(r.filter(|r| *r >= lo && *r <= hi).map(make))
            }
            NumOp::SaturatingAdd | NumOp::SaturatingSub | NumOp::SaturatingMul => {
                let (x, y) = (i(&a)?, i(&b)?);
                let r = match op {
                    NumOp::SaturatingAdd => x.saturating_add(y),
                    NumOp::SaturatingSub => x.saturating_sub(y),
                    _ => x.saturating_mul(y),
                };
                Ok(make(r.clamp(lo, hi)))
            }
            NumOp::Sqrt | NumOp::Exp | NumOp::Log => Err(self.internal("float operation on an integer")),
        }
    }

    /// A scoped directory-capability operation, routed through [`HostEnv`].
    pub(super) fn dir_op(&mut self, d: DirValue, op: &str, args: Vec<Value<'p>>) -> R<Value<'p>> {
        let s = |i: usize| -> R<Rc<str>> {
            match args.get(i) {
                Some(Value::Str(s)) => Ok(s.clone()),
                _ => Err(self.internal(format!("`{}` received arguments of the wrong type", op))),
            }
        };
        let p = s(0)?;
        let r = match (d, op) {
            (DirValue::Read(h), "read_at") => self.host.dir_read_text(h, &p).map(|t| Value::Str(Rc::from(t))),
            (DirValue::Read(h), "read_bytes_at") => self.host.dir_read_bytes(h, &p).map(|b| Value::Bytes(Rc::from(b))),
            (DirValue::Read(h), "read_range_at") => {
                let offset = self.int(&args[1])?;
                let len = self.int(&args[2])?;
                self.host.dir_read_range(h, &p, offset, len).map(|b| Value::Bytes(Rc::from(b)))
            }
            (DirValue::Read(h), "list_at") => self.host.dir_list_dir(h, &p).map(|xs| Value::Array(Rc::new(xs.into_iter().map(|x| Value::Str(Rc::from(x))).collect()))),
            (DirValue::Write(h), "write_at") => {
                let c = s(1)?;
                self.host.dir_write_text(h, &p, &c).map(|()| Value::Unit)
            }
            _ => return Err(self.trap(TrapCategory::UnhandledEffect, "E_UNHANDLED_EFFECT", format!("this directory handle does not provide `{}`", op))),
        };
        self.check_host_fatal()?;
        self.io_result(r, &p)
    }

    /// `call` on the host, unless `arg` is a `ker.caps` denial marker: a
    /// path, environment name or host that an instrumented scope check
    /// refused ([`crate::pkg::scope`]). That is refused here with
    /// `PermissionDenied`, worded by `denied`, and no host is called: no
    /// `HostEnv` ever sees a denied argument, so none can record, replay or
    /// act on one.
    fn unless_denied<T>(&mut self, arg: &str, denied: fn(&str) -> String, call: impl FnOnce(&mut dyn HostEnv) -> Result<T, HostIoError>) -> Result<T, HostIoError> {
        match arg.strip_prefix(CAPS_DENIED_PREFIX) {
            Some(m) => Err(HostIoError { kind: IoKind::PermissionDenied, message: denied(m) }),
            None => call(&mut *self.host),
        }
    }

    /// A host I/O outcome as the program's `Result[_, IoError]`.
    fn io_result(&self, r: Result<Value<'p>, HostIoError>, path: &str) -> R<Value<'p>> {
        let prog = self.prog;
        let (Some(rt), Some(et), Some(kt)) = (prog.std_type("Result"), prog.std_type("IoError"), prog.std_type("IoErrorKind")) else {
            return Err(self.internal("std Result / IoError is missing"));
        };
        Ok(match r {
            Ok(v) => Value::Ctor(rt, 0, Rc::from(vec![v])),
            Err(e) => {
                let kind = Value::Ctor(kt, e.kind.tag(), self.empty.clone());
                let err = Value::Ctor(et, 0, Rc::from(vec![kind, Value::Str(Rc::from(path)), Value::Str(Rc::from(e.message))]));
                Value::Ctor(rt, 1, Rc::from(vec![err]))
            }
        })
    }
}

//! `std::device` under `ker run --eval` (v1.1).
//!
//! The evaluator has no accelerator: every session runs its kernels on the
//! CPU oracle (the kernel's own host function), so `--eval` is the
//! reference semantics a device must match. A pinned non-reference device
//! still enforces its manifest: a tensor or kernel of a dtype the device
//! does not support fails with `DeviceError::DtypeUnsupported`, as the
//! plugin would.
//!
//! The prelude's `prim__device_*` wrappers drive these primitives: each
//! returns a status (0, or a `DeviceError` tag 1..6) and leaves its result
//! (a handle, the error message, a tensor, output handles) in a take slot.

use std::collections::HashMap;
use std::rc::Rc;

use super::machine::{Machine, R};
use super::tensor_ops::scalar_value;
use super::value::Value;
use crate::core_ir::{BuiltinOp, IrType};
use crate::device::REFERENCE_DEVICE;
use crate::tensor::{DType, TensorVal};

const UNAVAILABLE: i64 = 1;
const DTYPE_UNSUPPORTED: i64 = 3;
const OP_UNSUPPORTED: i64 = 4;
const LOST: i64 = 5;

/// One open session.
struct Session {
    name: String,
    /// Index into the program's verified pins (`None` for "reference").
    pin: Option<usize>,
}

/// A tensor resident on a session.
struct DevTensor {
    session: usize,
    value: Rc<TensorVal>,
    /// Marked by `device::donate`: the next run consumes it.
    donated: bool,
}

/// The evaluator's device state.
#[derive(Default)]
pub(crate) struct DeviceState<'p> {
    sessions: Vec<Option<Session>>,
    tensors: HashMap<i64, DevTensor>,
    next_tensor: i64,
    /// `device::compile`'s kernels: the host function and its spec key.
    kernels: Vec<(Value<'p>, String)>,
    /// Compiled programs: (session, kernel).
    programs: Vec<(usize, usize)>,
    take_handle: i64,
    take_err: String,
    take_tensor: Option<Rc<TensorVal>>,
    take_outputs: Vec<i64>,
}

impl<'p, 'h> Machine<'p, 'h> {
    fn dev_fail(&mut self, status: i64, msg: String) -> Value<'p> {
        self.device.take_err = msg;
        Value::Int(status)
    }

    fn dev_session(&self, h: i64) -> Result<usize, String> {
        match usize::try_from(h).ok().filter(|i| self.device.sessions.get(*i).is_some_and(|s| s.is_some())) {
            Some(i) => Ok(i),
            None => Err("the device session is closed".to_string()),
        }
    }

    fn dev_manifest(&self, s: usize) -> Option<(&str, &crate::device::AccelManifest)> {
        let sess = self.device.sessions[s].as_ref()?;
        let pin = self.prog.device.pins.get(sess.pin?)?;
        Some((sess.name.as_str(), &pin.manifest))
    }

    /// Whether session `s`'s device supports `dt` (`Err` names why not).
    fn dev_dtype_ok(&self, s: usize, dt: DType, what: &str) -> Result<(), String> {
        match self.dev_manifest(s) {
            Some((name, m)) if !m.supports(dt) => Err(format!(
                "device \"{name}\" does not support {} {what} (its manifest lists {})",
                crate::device::dtype_name(dt),
                m.dtypes.join(", ")
            )),
            _ => Ok(()),
        }
    }

    fn dev_int(&self, v: &Value<'p>) -> R<i64> {
        match v {
            Value::Int(n) => Ok(*n),
            _ => Err(self.internal("device: expected an Int handle")),
        }
    }

    /// Run one `std::device` primitive.
    pub(super) fn device_builtin(&mut self, op: BuiltinOp, a: Value<'p>, b: Value<'p>, c: Value<'p>) -> R<Value<'p>> {
        use BuiltinOp::*;
        Ok(match op {
            DeviceOpen => {
                let Value::Str(name) = &a else { return Err(self.internal("device::open: expected a name")) };
                let pin = if &**name == REFERENCE_DEVICE {
                    None
                } else {
                    match self.prog.device.pins.iter().position(|p| p.name == **name) {
                        Some(i) => Some(i),
                        None => return Ok(self.dev_fail(UNAVAILABLE, format!("device \"{name}\" is not pinned in ker.caps"))),
                    }
                };
                self.device.sessions.push(Some(Session { name: name.to_string(), pin }));
                self.device.take_handle = self.device.sessions.len() as i64 - 1;
                Value::Int(0)
            }
            DeviceClose => {
                let h = self.dev_int(&a)?;
                if let Ok(s) = self.dev_session(h) {
                    self.device.sessions[s] = None;
                    self.device.tensors.retain(|_, t| t.session != s);
                }
                Value::Unit
            }
            DeviceTakeHandle => Value::Int(self.device.take_handle),
            DeviceTakeErr => Value::Str(Rc::from(std::mem::take(&mut self.device.take_err))),
            DeviceTakeTensor => match self.device.take_tensor.take() {
                Some(t) => Value::Tensor(t),
                None => return Err(self.internal("device: no downloaded tensor")),
            },
            DeviceTakeOutputs => Value::Array(Rc::new(std::mem::take(&mut self.device.take_outputs).into_iter().map(Value::Int).collect())),
            DeviceUpload => {
                let h = self.dev_int(&a)?;
                let s = match self.dev_session(h) {
                    Ok(s) => s,
                    Err(m) => return Ok(self.dev_fail(LOST, m)),
                };
                let Value::Tensor(t) = &b else { return Err(self.internal("device::to_device: expected a tensor")) };
                if let Err(m) = self.dev_dtype_ok(s, t.dtype(), "tensors") {
                    return Ok(self.dev_fail(DTYPE_UNSUPPORTED, m));
                }
                let id = self.dev_store(s, t.clone());
                self.device.take_handle = id;
                Value::Int(0)
            }
            DeviceDownload => {
                let (h, x) = (self.dev_int(&a)?, self.dev_int(&b)?);
                let s = match self.dev_session(h) {
                    Ok(s) => s,
                    Err(m) => return Ok(self.dev_fail(LOST, m)),
                };
                match self.device.tensors.get(&x).filter(|t| t.session == s) {
                    Some(t) => {
                        self.device.take_tensor = Some(t.value.clone());
                        Value::Int(0)
                    }
                    None => self.dev_fail(LOST, "the device tensor was donated to a kernel run or belongs to a closed session".into()),
                }
            }
            DeviceSync => {
                let h = self.dev_int(&a)?;
                match self.dev_session(h) {
                    Ok(_) => Value::Int(0),
                    Err(m) => self.dev_fail(LOST, m),
                }
            }
            DeviceInfo => {
                let h = self.dev_int(&a)?;
                let text = match self.dev_session(h) {
                    Ok(s) => {
                        let sess = self.device.sessions[s].as_ref().map(|x| (x.name.clone(), x.pin));
                        match sess {
                            Some((name, Some(p))) => {
                                let pin = &self.prog.device.pins[p];
                                if let Some(caps) = &pin.manifest.caps {
                                    caps.clone()
                                } else {
                                    format!("{name}: target {} (plugin sha256:{}), run on the CPU oracle under --eval", pin.target, pin.plugin_sha256)
                                }
                            }
                            Some((_, None)) => "ker-reference-cpu-v1;dtypes=f64,f32,bf16,f16,i64,i32,i1;numerics=exact-oracle;acc_f16=f64;acc_bf16=f64".into(),
                            None => "closed".into(),
                        }
                    }
                    Err(m) => m,
                };
                Value::Str(Rc::from(text))
            }
            DeviceKernel => {
                let Value::Str(key) = &b else { return Err(self.internal("device: expected a kernel key")) };
                let key = key.to_string();
                self.device.kernels.push((a, key));
                Value::Int(self.device.kernels.len() as i64 - 1)
            }
            DeviceCompile => {
                let (h, k) = (self.dev_int(&a)?, self.dev_int(&c)?);
                let s = match self.dev_session(h) {
                    Ok(s) => s,
                    Err(m) => return Ok(self.dev_fail(LOST, m)),
                };
                let Some(key) = usize::try_from(k).ok().and_then(|k| self.device.kernels.get(k)).map(|x| x.1.clone()) else {
                    return Err(self.internal("device::compile: unknown kernel"));
                };
                if let Some(spec) = self.prog.device.kernel(&key) {
                    for dt in spec.dtypes() {
                        if let Err(m) = self.dev_dtype_ok(s, dt, &format!("values (kernel `{key}`)")) {
                            return Ok(self.dev_fail(DTYPE_UNSUPPORTED, m));
                        }
                    }
                    if let Some((name, m)) = self.dev_manifest(s) {
                        if let Some(op) = m.unsupported_ops.iter().find(|o| spec.mlir.contains(&format!("stablehlo.{o} "))) {
                            let msg = format!("device \"{name}\" does not support `stablehlo.{op}` (kernel `{key}`)");
                            return Ok(self.dev_fail(OP_UNSUPPORTED, msg));
                        }
                    }
                }
                self.device.programs.push((s, k as usize));
                self.device.take_handle = self.device.programs.len() as i64 - 1;
                Value::Int(0)
            }
            DeviceRun => {
                let (h, p) = (self.dev_int(&a)?, self.dev_int(&b)?);
                let s = match self.dev_session(h) {
                    Ok(s) => s,
                    Err(m) => return Ok(self.dev_fail(LOST, m)),
                };
                let Value::Array(ins) = &c else { return Err(self.internal("device: expected input handles")) };
                let mut handles = Vec::with_capacity(ins.len());
                for v in ins.iter() {
                    handles.push(self.dev_int(v)?);
                }
                drop(c);
                self.dev_run(s, p, &handles)?
            }
            DeviceDonate => {
                let x = self.dev_int(&a)?;
                if let Some(t) = self.device.tensors.get_mut(&x) {
                    t.donated = true;
                }
                Value::Int(x)
            }
            _ => return Err(self.internal("not a device primitive")),
        })
    }

    fn dev_store(&mut self, session: usize, value: Rc<TensorVal>) -> i64 {
        let id = self.device.next_tensor;
        self.device.next_tensor += 1;
        self.device.tensors.insert(id, DevTensor { session, value, donated: false });
        id
    }

    /// Run program `p` on the oracle: rebuild the kernel's host arguments
    /// from the input tensors, call it, and store its flattened results.
    fn dev_run(&mut self, s: usize, p: i64, handles: &[i64]) -> R<Value<'p>> {
        let Some(&(ps, k)) = usize::try_from(p).ok().and_then(|p| self.device.programs.get(p)) else {
            return Err(self.internal("device: unknown program"));
        };
        if ps != s {
            return Ok(self.dev_fail(LOST, "the kernel was compiled for another session".into()));
        }
        let mut inputs = Vec::with_capacity(handles.len());
        for h in handles {
            match self.device.tensors.get(h).filter(|t| t.session == s) {
                Some(t) => inputs.push(t.value.clone()),
                None => return Ok(self.dev_fail(LOST, "a kernel input was donated to an earlier run or belongs to a closed session".into())),
            }
        }
        let (kernel, key) = (self.device.kernels[k].0.clone(), self.device.kernels[k].1.clone());
        let Value::Closure(clo) = &kernel else { return Err(self.internal("device: the kernel is not a function")) };
        let f = &self.prog.functions[clo.func.index()];
        let ncap = clo.captures.len();
        let ptys: Vec<IrType> = f.params.iter().map(|(_, t)| t.clone()).collect();
        let ret = f.ret.clone();
        let mut next = inputs.into_iter();
        let mut args = clo.captures.clone();
        for t in &ptys {
            args.push(self.dev_arg(t, &mut next)?);
        }
        debug_assert!(args.len() == ncap + ptys.len());
        let func = clo.func;
        drop(kernel);
        // An out-of-range index inside a kernel is the device's guard
        // failing: the same `bounds: tensor index` trap native code raises
        // before publishing any output.
        let out = match self.call_nested(func, args) {
            Ok(v) => v,
            Err(mut e) if e.category == super::trap::TrapCategory::Bounds && !e.is_unhandled_throw => {
                e.message = format!("bounds: tensor index (device kernel `{key}`): {}", e.message);
                return Err(e);
            }
            Err(e) => return Err(e),
        };
        // Donated inputs are consumed by the run.
        for h in handles {
            if self.device.tensors.get(h).is_some_and(|t| t.donated) {
                self.device.tensors.remove(h);
            }
        }
        let out_dtypes: Vec<DType> = self.prog.device.kernel(&key).map(|sp| sp.outputs.iter().map(|(d, _)| *d).collect()).unwrap_or_default();
        let mut leaves = Vec::new();
        self.dev_leaves(&out, &ret, &out_dtypes, &mut leaves)?;
        let ids = leaves.into_iter().map(|t| self.dev_store(s, t)).collect();
        self.device.take_outputs = ids;
        Ok(Value::Int(0))
    }

    /// The host value of a kernel parameter of type `t`, from the next
    /// input tensors.
    fn dev_arg(&self, t: &IrType, next: &mut std::vec::IntoIter<Rc<TensorVal>>) -> R<Value<'p>> {
        if let IrType::Tuple(ts) = t {
            let mut xs = Vec::with_capacity(ts.len());
            for et in ts {
                xs.push(self.dev_arg(et, next)?);
            }
            return Ok(Value::Tuple(Rc::from(xs)));
        }
        let Some(x) = next.next() else { return Err(self.internal("device: too few kernel inputs")) };
        if matches!(t, IrType::Tensor(..)) {
            return Ok(Value::Tensor(x));
        }
        match x.item() {
            Some(sc) => Ok(scalar_value(x.dtype(), sc)),
            None => Err(self.internal("device: a scalar kernel input is not a rank-0 tensor")),
        }
    }

    /// Flatten a kernel result into device tensors (scalars become rank-0
    /// tensors of the kernel spec's output dtype).
    fn dev_leaves(&self, v: &Value<'p>, t: &IrType, dtypes: &[DType], out: &mut Vec<Rc<TensorVal>>) -> R<()> {
        if let (IrType::Tuple(ts), Value::Tuple(xs)) = (t, v) {
            for (et, x) in ts.iter().zip(xs.iter()) {
                self.dev_leaves(x, et, dtypes, out)?;
            }
            return Ok(());
        }
        let dt = dtypes.get(out.len()).copied();
        let r = match v {
            Value::Tensor(x) => {
                out.push(x.clone());
                return Ok(());
            }
            Value::Float(x) => TensorVal::from_f64_as(dt.unwrap_or(DType::F64), &[], vec![*x]),
            Value::F32(x) => TensorVal::from_f64_as(dt.unwrap_or(DType::F32), &[], vec![*x as f64]),
            Value::Int(i) => TensorVal::scalar_i64(dt.unwrap_or(DType::I64), *i),
            Value::Bool(b) => TensorVal::from_bool(&[], vec![*b]),
            _ => return Err(self.internal("device: a kernel result is not a tensor or scalar")),
        };
        match r {
            Ok(x) => {
                out.push(Rc::new(x));
                Ok(())
            }
            Err(e) => Err(self.internal(format!("device: {e:?}"))),
        }
    }
}

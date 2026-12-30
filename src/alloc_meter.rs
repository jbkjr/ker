//! Thread-local allocation meter for the termination pass.
//!
//! Counts bytes requested (`alloc`, `alloc_zeroed`, and `realloc` new size) and
//! peak live bytes above start (`alloc`/`dealloc`/`realloc` delta) on the
//! current thread while a [`Count`] guard is active. Never panics and never
//! allocates inside any `GlobalAlloc` method. When no guard is active
//! (`ACTIVE == 0`), each method forwards straight to [`std::alloc::System`] as
//! a tail call; binaries that do not install [`Counting`] get no byte limit.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};

static ACTIVE: AtomicUsize = AtomicUsize::new(0);

struct LocalState {
    on: Cell<bool>,
    requested: Cell<u64>,
    live: Cell<i64>,
    peak: Cell<i64>,
}

thread_local! {
    static LOCAL: LocalState = const {
        LocalState {
            on: Cell::new(false),
            requested: Cell::new(0),
            live: Cell::new(0),
            peak: Cell::new(0),
        }
    };
}

/// Global allocator forwarding to [`std::alloc::System`] and counting
/// allocations only on threads holding an active [`Count`] guard.
pub struct Counting;

#[inline]
fn record_alloc(st: &LocalState, size: usize) {
    if st.on.get() {
        st.requested.set(st.requested.get().saturating_add(size as u64));
        let next = st.live.get().saturating_add(size as i64);
        st.live.set(next);
        if next > st.peak.get() {
            st.peak.set(next);
        }
    }
}

#[cold]
#[inline(never)]
// SAFETY: `layout` is forwarded unchanged to `System::alloc`, so the caller's
// contract is `GlobalAlloc::alloc`'s; `LOCAL` has a `const` initializer and no
// destructor, so `LOCAL.with` cannot allocate through Rust or panic.
unsafe fn alloc_counted(layout: Layout) -> *mut u8 {
    // SAFETY: Caller upholds `GlobalAlloc::alloc`'s contract for `layout`.
    let ptr = unsafe { System.alloc(layout) };
    if !ptr.is_null() {
        LOCAL.with(|st| record_alloc(st, layout.size()));
    }
    ptr
}

#[cold]
#[inline(never)]
// SAFETY: `layout` is forwarded unchanged to `System::alloc_zeroed`, so the
// caller's contract is `GlobalAlloc::alloc_zeroed`'s; `LOCAL` has a `const`
// initializer and no destructor, so `LOCAL.with` cannot allocate or panic.
unsafe fn alloc_zeroed_counted(layout: Layout) -> *mut u8 {
    // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed`'s contract for `layout`.
    let ptr = unsafe { System.alloc_zeroed(layout) };
    if !ptr.is_null() {
        LOCAL.with(|st| record_alloc(st, layout.size()));
    }
    ptr
}

#[cold]
#[inline(never)]
// SAFETY: `ptr` and `layout` are forwarded unchanged to `System::dealloc`, so
// the caller's contract is `GlobalAlloc::dealloc`'s; `LOCAL` has a `const`
// initializer and no destructor, so `LOCAL.with` cannot allocate or panic.
unsafe fn dealloc_counted(ptr: *mut u8, layout: Layout) {
    // SAFETY: Caller upholds `GlobalAlloc::dealloc`'s contract for `ptr` and `layout`.
    unsafe { System.dealloc(ptr, layout) };
    let size = layout.size() as i64;
    LOCAL.with(|st| {
        if st.on.get() {
            st.live.set(st.live.get().saturating_sub(size));
        }
    });
}

#[cold]
#[inline(never)]
// SAFETY: `ptr`, `layout`, and `new_size` are forwarded unchanged to
// `System::realloc`, so the caller's contract is `GlobalAlloc::realloc`'s;
// `LOCAL` has a `const` initializer and no destructor, so `LOCAL.with` cannot
// allocate through Rust or panic.
unsafe fn realloc_counted(ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
    // SAFETY: Caller upholds `GlobalAlloc::realloc`'s contract for `ptr`, `layout`, and `new_size`.
    let out = unsafe { System.realloc(ptr, layout, new_size) };
    if !out.is_null() {
        let delta = (new_size as i64).saturating_sub(layout.size() as i64);
        LOCAL.with(|st| {
            if st.on.get() {
                st.requested.set(st.requested.get().saturating_add(new_size as u64));
                let next = st.live.get().saturating_add(delta);
                st.live.set(next);
                if next > st.peak.get() {
                    st.peak.set(next);
                }
            }
        });
    }
    out
}

// SAFETY: Every `GlobalAlloc` method forwards all arguments unchanged to
// `std::alloc::System`, preserving `System`'s alignment, nullability, and
// aliasing guarantees; the counted slow paths only touch `const`-initialized,
// destructor-free thread-local `Cell`s and cannot re-enter this allocator or
// panic.
unsafe impl GlobalAlloc for Counting {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) == 0 {
            // SAFETY: Caller upholds `GlobalAlloc::alloc`'s contract for `layout`.
            unsafe { System.alloc(layout) }
        } else {
            // SAFETY: Caller upholds `GlobalAlloc::alloc`'s contract for `layout`.
            unsafe { alloc_counted(layout) }
        }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) == 0 {
            // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed`'s contract for `layout`.
            unsafe { System.alloc_zeroed(layout) }
        } else {
            // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed`'s contract for `layout`.
            unsafe { alloc_zeroed_counted(layout) }
        }
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ACTIVE.load(Ordering::Relaxed) == 0 {
            // SAFETY: Caller upholds `GlobalAlloc::dealloc`'s contract for `ptr` and `layout`.
            unsafe { System.dealloc(ptr, layout) }
        } else {
            // SAFETY: Caller upholds `GlobalAlloc::dealloc`'s contract for `ptr` and `layout`.
            unsafe { dealloc_counted(ptr, layout) }
        }
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) == 0 {
            // SAFETY: Caller upholds `GlobalAlloc::realloc`'s contract for `ptr`, `layout`, and `new_size`.
            unsafe { System.realloc(ptr, layout, new_size) }
        } else {
            // SAFETY: Caller upholds `GlobalAlloc::realloc`'s contract for `ptr`, `layout`, and `new_size`.
            unsafe { realloc_counted(ptr, layout, new_size) }
        }
    }
}

/// Guard that starts byte counting on the current thread and restores the
/// enclosing state when dropped. Nested guards must be dropped inner first.
#[derive(Debug)]
pub struct Count {
    was_on: bool,
    prev_requested: u64,
    prev_live: i64,
    prev_peak: i64,
    _not_send: PhantomData<*const ()>,
}

impl Count {
    /// Start a fresh byte count on the current thread, saving any outer count
    /// so dropping this guard restores it. Nested guards must be dropped inner
    /// first.
    pub fn begin() -> Count {
        let (was_on, prev_requested, prev_live, prev_peak) = LOCAL.with(|st| {
            let prev = (st.on.get(), st.requested.get(), st.live.get(), st.peak.get());
            st.requested.set(0);
            st.live.set(0);
            st.peak.set(0);
            st.on.set(true);
            prev
        });
        ACTIVE.fetch_add(1, Ordering::Relaxed);
        Count { was_on, prev_requested, prev_live, prev_peak, _not_send: PhantomData }
    }

    /// Cumulative bytes requested on this thread since `begin`.
    #[inline]
    pub fn requested(&self) -> u64 {
        LOCAL.with(|st| st.requested.get())
    }

    /// Current net live bytes above start on this thread, clamped at zero.
    #[inline]
    pub fn live(&self) -> u64 {
        LOCAL.with(|st| st.live.get().max(0) as u64)
    }

    /// Peak live bytes above start on this thread since `begin`.
    #[inline]
    pub fn peak(&self) -> u64 {
        LOCAL.with(|st| st.peak.get().max(0) as u64)
    }
}

impl Drop for Count {
    fn drop(&mut self) {
        LOCAL.with(|st| {
            st.on.set(self.was_on);
            st.requested.set(self.prev_requested);
            st.live.set(self.prev_live);
            st.peak.set(self.prev_peak);
        });
        ACTIVE.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Number of active [`Count`] guards across all threads.
pub fn active_count() -> usize {
    ACTIVE.load(Ordering::Relaxed)
}

/// Whether the current thread is actively counting allocations.
pub fn is_active_on_thread() -> bool {
    LOCAL.with(|st| st.on.get())
}

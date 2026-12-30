//! Interned type identities for the termination pass.
//!
//! Stores normalized type identities, argument lists, and record field rows in
//! fixed-size arena blocks indexed by seeded open-addressed hash tables. All
//! traversals, substitutions, normalizations, and decodings run iteratively on
//! explicit stacks.

use std::cell::RefCell;
use std::collections::hash_map::RandomState;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hash, Hasher};
use std::marker::PhantomData;
use std::mem;
use std::rc::Rc;
#[cfg(debug_assertions)]
use std::sync::atomic::{AtomicU32, Ordering};

use crate::types::{Ty, TyCon, FIELD_PREFIX};

use super::Unsupported;

/// Error returned by [`IdTable`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdError {
    /// A table namespace or backing pool reached its entry cap.
    TooLarge,
    /// A requested list slice or tail offset lies outside the list bounds.
    OutOfBounds,
}

impl IdError {
    /// Convert into the termination pass's [`Unsupported`] record at line 1.
    #[inline]
    pub fn into_unsupported(self) -> Unsupported {
        match self {
            IdError::TooLarge => Unsupported::new("too_large", 1),
            IdError::OutOfBounds => Unsupported::new("id_list_range", 1),
        }
    }
}

/// Sentinel stored in empty slots of open-addressed hash tables.
const EMPTY_SLOT: u32 = u32::MAX;

/// Initial power-of-two capacity of an open-addressed index once non-empty.
const INITIAL_INDEX_CAP: usize = 16;

/// Fixed block size for node and list arenas.
const ARENA_BLOCK: usize = 128;

/// Fixed block size for field-name and field-span arenas.
const FIELD_BLOCK: usize = 128;

/// Bit flag: an unsettled unification variable (`Ty::Var`) appears in the node or list.
const FLAG_HAS_VAR: u8 = 1 << 0;

/// Bit flag: applying identity normalization to the decoded node or list can change it.
const FLAG_NON_NORMAL: u8 = 1 << 1;

#[cfg(debug_assertions)]
static NEXT_TABLE_ID: AtomicU32 = AtomicU32::new(1);

/// Numbered handle to an interned type identity inside one [`IdTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IdTy {
    index: u32,
    #[cfg(debug_assertions)]
    table_id: u32,
}

impl IdTy {
    #[inline]
    fn new(index: u32, #[cfg(debug_assertions)] table_id: u32) -> Self {
        Self {
            index,
            #[cfg(debug_assertions)]
            table_id,
        }
    }

    /// Numeric slot index inside its owning [`IdTable`].
    #[inline]
    pub fn raw_index(self) -> u32 {
        self.index
    }
}

/// Numbered handle to an interned slice of [`IdTy`] values inside one [`IdTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IdList {
    index: u32,
    #[cfg(debug_assertions)]
    table_id: u32,
}

impl IdList {
    /// Handle to the empty list `[]`, valid in every [`IdTable`].
    pub const EMPTY: IdList = IdList {
        index: 0,
        #[cfg(debug_assertions)]
        table_id: 0,
    };

    #[inline]
    fn new(index: u32, #[cfg(debug_assertions)] table_id: u32) -> Self {
        Self {
            index,
            #[cfg(debug_assertions)]
            table_id,
        }
    }

    /// Whether this handle denotes the empty list.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.index == 0
    }

    /// Numeric slot index inside its owning [`IdTable`].
    #[inline]
    pub fn raw_index(self) -> u32 {
        self.index
    }
}

impl Default for IdList {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Numbered handle to an interned row label string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FieldSym(u32);

impl FieldSym {
    /// Numeric slot index inside its owning [`IdTable`].
    #[inline]
    pub fn raw_index(self) -> u32 {
        self.0
    }
}

/// Numbered handle to an interned sequence of `(FieldSym, IdList)` entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FieldList(u32);

impl FieldList {
    /// Numeric slot index inside its owning [`IdTable`].
    #[inline]
    pub fn raw_index(self) -> u32 {
        self.0
    }
}

/// Stored representation of one interned type identity node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IdNode {
    Var(u32),
    Rigid(u32),
    Gen(u32),
    RowEmpty,
    Error,
    Con(TyCon, IdList),
    Tuple(IdList),
    /// Function type with an empty effect row (`Ty::RowEmpty`).
    Fn(IdList, IdTy),
    /// Function type with a non-empty raw effect row (retained inside raw non-row tails).
    FnWithRow(IdList, IdTy, IdTy),
    Record(IdTy),
    /// Non-empty row extension chain ending in a non-`RecordRow` tail.
    RecordRow {
        fields: FieldList,
        tail: IdTy,
    },
}

/// Borrowed view over either a raw [`Ty`] or an interned [`IdTy`].
#[derive(Clone, Copy, Debug)]
pub enum TyView<'a> {
    Raw(&'a Ty),
    Interned(IdTy),
}

/// Split a `Ty::RowExt` chain into borrowed `(label, args)` slices and the
/// trailing non-`RowExt` tail without cloning any `Ty` or `String`.
pub fn split_row_ref(row: &Ty) -> (Vec<(&str, &[Ty])>, &Ty) {
    let mut labels = Vec::new();
    let mut cur = row;
    loop {
        match cur {
            Ty::RowExt(l, a, r) => {
                labels.push((l.as_str(), a.as_slice()));
                cur = r;
            }
            other => return (labels, other),
        }
    }
}

/// Fixed-block append-only arena whose allocated blocks never move or reallocate.
struct BlockArena<T, const BLOCK: usize> {
    blocks: Vec<Vec<T>>,
    len: usize,
}

impl<T, const BLOCK: usize> BlockArena<T, BLOCK> {
    const fn new() -> Self {
        Self { blocks: Vec::new(), len: 0 }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn get(&self, index: usize) -> &T {
        let b = index / BLOCK;
        let o = index % BLOCK;
        &self.blocks[b][o]
    }

    fn push(&mut self, value: T) -> usize {
        let idx = self.len;
        let b = idx / BLOCK;
        if b == self.blocks.len() {
            self.blocks.push(Vec::with_capacity(BLOCK));
        }
        self.blocks[b].push(value);
        self.len += 1;
        idx
    }

    fn extend_from_slice(&mut self, items: &[T]) -> usize
    where
        T: Copy,
    {
        let start = self.len;
        let mut remaining = items;
        while !remaining.is_empty() {
            let b = self.len / BLOCK;
            if b == self.blocks.len() {
                self.blocks.push(Vec::with_capacity(BLOCK));
            }
            let block = &mut self.blocks[b];
            let avail = BLOCK - block.len();
            let take = avail.min(remaining.len());
            block.extend_from_slice(&remaining[..take]);
            self.len += take;
            remaining = &remaining[take..];
        }
        start
    }

    fn heap_bytes(&self) -> usize {
        let dir = self.blocks.capacity() * mem::size_of::<Vec<T>>();
        let payload: usize = self.blocks.iter().map(|b| b.capacity() * mem::size_of::<T>()).sum();
        dir + payload
    }
}

/// Seeded open-addressed hash table storing arena indices (`EMPTY_SLOT` for empty).
/// Capacity grows strictly as a function of entry count.
struct OpenIndex {
    slots: Vec<u32>,
}

impl OpenIndex {
    const fn new() -> Self {
        Self { slots: Vec::new() }
    }

    #[inline]
    fn cap(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    fn heap_bytes(&self) -> usize {
        self.slots.capacity() * mem::size_of::<u32>()
    }

    #[inline]
    fn lookup(&self, hash: u64, mut eq: impl FnMut(u32) -> bool) -> Option<u32> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let entry = self.slots[pos];
            if entry == EMPTY_SLOT {
                return None;
            }
            if eq(entry) {
                return Some(entry);
            }
            pos = (pos + 1) & mask;
        }
    }

    /// Ensure there is capacity for `next_len` entries, growing strictly as a
    /// function of entry count.
    fn ensure_capacity(
        &mut self,
        next_len: usize,
        mut hash_existing: impl FnMut(u32) -> u64,
    ) -> Result<(), IdError> {
        let cur_cap = self.slots.len();
        let target_cap = if cur_cap == 0 {
            INITIAL_INDEX_CAP
        } else if next_len.saturating_mul(100) > cur_cap.saturating_mul(65) {
            let Some(doubled) = cur_cap.checked_mul(2) else {
                return Err(IdError::TooLarge);
            };
            if doubled > u32::MAX as usize {
                return Err(IdError::TooLarge);
            }
            doubled
        } else {
            return Ok(());
        };

        let mut new_slots = vec![EMPTY_SLOT; target_cap];
        let mask = target_cap - 1;
        let existing = next_len - 1;
        for id in 0..existing {
            let h = hash_existing(id as u32);
            let mut pos = (h as usize) & mask;
            while new_slots[pos] != EMPTY_SLOT {
                pos = (pos + 1) & mask;
            }
            new_slots[pos] = id as u32;
        }
        self.slots = new_slots;
        Ok(())
    }

    #[inline]
    fn insert_unique(&mut self, hash: u64, id: u32) {
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        while self.slots[pos] != EMPTY_SLOT {
            pos = (pos + 1) & mask;
        }
        self.slots[pos] = id;
    }
}

/// Summary of entries, index capacities, and kept bytes inside an [`IdTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableStats {
    pub nodes: usize,
    pub lists: usize,
    pub list_pool_elems: usize,
    pub field_names: usize,
    pub field_lists: usize,
    pub field_pool_elems: usize,
    pub node_index_cap: usize,
    pub list_index_cap: usize,
    pub field_name_index_cap: usize,
    pub field_list_index_cap: usize,
    pub kept_bytes: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Norm,
    Raw,
}

struct IdTableInner {
    #[cfg(debug_assertions)]
    table_id: u32,
    cap: u32,
    hasher: RandomState,

    nodes: BlockArena<IdNode, ARENA_BLOCK>,
    node_gen_masks: BlockArena<u64, ARENA_BLOCK>,
    node_flags: BlockArena<u8, ARENA_BLOCK>,
    node_index: OpenIndex,

    list_pool: BlockArena<IdTy, ARENA_BLOCK>,
    list_spans: BlockArena<(u32, u32), ARENA_BLOCK>,
    list_gen_masks: BlockArena<u64, ARENA_BLOCK>,
    list_flags: BlockArena<u8, ARENA_BLOCK>,
    list_index: OpenIndex,

    field_names: BlockArena<Box<str>, FIELD_BLOCK>,
    field_name_bytes: usize,
    field_name_index: OpenIndex,

    field_pool: BlockArena<(FieldSym, IdList), ARENA_BLOCK>,
    field_spans: BlockArena<(u32, u32), FIELD_BLOCK>,
    field_list_index: OpenIndex,
}

impl IdTableInner {
    fn new(cap: u32) -> Self {
        Self {
            #[cfg(debug_assertions)]
            table_id: NEXT_TABLE_ID.fetch_add(1, Ordering::Relaxed),
            cap,
            hasher: RandomState::new(),
            nodes: BlockArena::new(),
            node_gen_masks: BlockArena::new(),
            node_flags: BlockArena::new(),
            node_index: OpenIndex::new(),
            list_pool: BlockArena::new(),
            list_spans: BlockArena::new(),
            list_gen_masks: BlockArena::new(),
            list_flags: BlockArena::new(),
            list_index: OpenIndex::new(),
            field_names: BlockArena::new(),
            field_name_bytes: 0,
            field_name_index: OpenIndex::new(),
            field_pool: BlockArena::new(),
            field_spans: BlockArena::new(),
            field_list_index: OpenIndex::new(),
        }
    }

    #[inline]
    fn check_id(&self, id: IdTy) {
        #[cfg(debug_assertions)]
        debug_assert_eq!(id.table_id, self.table_id, "IdTy used with a different IdTable");
        debug_assert!((id.index as usize) < self.nodes.len());
    }

    #[inline]
    fn check_list(&self, list: IdList) {
        #[cfg(debug_assertions)]
        debug_assert!(
            (list.index == 0 && list.table_id == 0) || list.table_id == self.table_id,
            "IdList used with a different IdTable"
        );
        debug_assert!(list.index == 0 || (list.index as usize - 1) < self.list_spans.len());
    }

    #[inline]
    fn make_id(&self, index: u32) -> IdTy {
        IdTy::new(
            index,
            #[cfg(debug_assertions)]
            self.table_id,
        )
    }

    #[inline]
    fn make_list(&self, slot_idx: u32) -> IdList {
        IdList::new(
            slot_idx + 1,
            #[cfg(debug_assertions)]
            self.table_id,
        )
    }

    #[inline]
    fn check_cap(&self, cur: usize, add: usize) -> Result<(), IdError> {
        let limit = self.cap as usize;
        match cur.checked_add(add) {
            Some(next) if next <= limit && next <= EMPTY_SLOT as usize => Ok(()),
            _ => Err(IdError::TooLarge),
        }
    }

    /// Bytes retained by the `Rc<RefCell<IdTableInner>>` allocation plus every
    /// arena block, directory, string buffer, and open-addressed index.
    fn kept_bytes(&self) -> usize {
        // `RcBox<RefCell<IdTableInner>>`: two `usize` refcounts + `RefCell<IdTableInner>`.
        let rc_box = 2 * mem::size_of::<usize>() + mem::size_of::<RefCell<IdTableInner>>();
        rc_box
            + self.nodes.heap_bytes()
            + self.node_gen_masks.heap_bytes()
            + self.node_flags.heap_bytes()
            + self.node_index.heap_bytes()
            + self.list_pool.heap_bytes()
            + self.list_spans.heap_bytes()
            + self.list_gen_masks.heap_bytes()
            + self.list_flags.heap_bytes()
            + self.list_index.heap_bytes()
            + self.field_names.heap_bytes()
            + self.field_name_bytes
            + self.field_name_index.heap_bytes()
            + self.field_pool.heap_bytes()
            + self.field_spans.heap_bytes()
            + self.field_list_index.heap_bytes()
    }

    #[inline]
    fn hash_node(&self, node: &IdNode) -> u64 {
        self.hasher.hash_one(node)
    }

    #[inline]
    fn hash_id_slice(&self, items: &[IdTy]) -> u64 {
        let mut h = self.hasher.build_hasher();
        items.len().hash(&mut h);
        for &id in items {
            id.index.hash(&mut h);
        }
        h.finish()
    }

    #[inline]
    fn list_eq_slice(&self, list_idx: u32, items: &[IdTy]) -> bool {
        let &(off, len) = self.list_spans.get(list_idx as usize);
        if len as usize != items.len() {
            return false;
        }
        let start = off as usize;
        for (i, &want) in items.iter().enumerate() {
            if self.list_pool.get(start + i).index != want.index {
                return false;
            }
        }
        true
    }

    #[inline]
    fn hash_str(&self, s: &str) -> u64 {
        self.hasher.hash_one(s)
    }

    #[inline]
    fn hash_field_slice(&self, items: &[(FieldSym, IdList)]) -> u64 {
        let mut h = self.hasher.build_hasher();
        items.len().hash(&mut h);
        for &(sym, list) in items {
            sym.0.hash(&mut h);
            list.index.hash(&mut h);
        }
        h.finish()
    }

    #[inline]
    fn field_list_eq_slice(&self, fl_idx: u32, items: &[(FieldSym, IdList)]) -> bool {
        let &(off, len) = self.field_spans.get(fl_idx as usize);
        if len as usize != items.len() {
            return false;
        }
        let start = off as usize;
        for (i, &(sym, list)) in items.iter().enumerate() {
            let &(esym, elist) = self.field_pool.get(start + i);
            if esym != sym || elist.index != list.index {
                return false;
            }
        }
        true
    }

    #[inline]
    fn node(&self, id: IdTy) -> IdNode {
        self.check_id(id);
        *self.nodes.get(id.index as usize)
    }

    #[inline]
    fn node_gen_mask(&self, id: IdTy) -> u64 {
        self.check_id(id);
        *self.node_gen_masks.get(id.index as usize)
    }

    #[inline]
    fn node_flags(&self, id: IdTy) -> u8 {
        self.check_id(id);
        *self.node_flags.get(id.index as usize)
    }

    #[inline]
    fn node_has_var(&self, id: IdTy) -> bool {
        (self.node_flags(id) & FLAG_HAS_VAR) != 0
    }

    #[inline]
    fn node_non_normal(&self, id: IdTy) -> bool {
        (self.node_flags(id) & FLAG_NON_NORMAL) != 0
    }

    #[inline]
    fn list_len(&self, list: IdList) -> usize {
        self.check_list(list);
        if list.index == 0 {
            0
        } else {
            self.list_spans.get(list.index as usize - 1).1 as usize
        }
    }

    #[inline]
    fn list_get(&self, list: IdList, index: usize) -> Option<IdTy> {
        self.check_list(list);
        if list.index == 0 {
            return None;
        }
        let &(off, len) = self.list_spans.get(list.index as usize - 1);
        if index < len as usize {
            Some(*self.list_pool.get(off as usize + index))
        } else {
            None
        }
    }

    #[inline]
    fn list_gen_mask(&self, list: IdList) -> u64 {
        self.check_list(list);
        if list.index == 0 {
            0
        } else {
            *self.list_gen_masks.get(list.index as usize - 1)
        }
    }

    #[inline]
    fn list_flags(&self, list: IdList) -> u8 {
        self.check_list(list);
        if list.index == 0 {
            0
        } else {
            *self.list_flags.get(list.index as usize - 1)
        }
    }

    #[inline]
    fn list_has_var(&self, list: IdList) -> bool {
        (self.list_flags(list) & FLAG_HAS_VAR) != 0
    }

    #[inline]
    fn list_non_normal(&self, list: IdList) -> bool {
        (self.list_flags(list) & FLAG_NON_NORMAL) != 0
    }

    #[inline]
    fn field_name_str(&self, sym: FieldSym) -> &str {
        self.field_names.get(sym.0 as usize)
    }

    #[inline]
    fn field_list_len(&self, fl: FieldList) -> usize {
        self.field_spans.get(fl.0 as usize).1 as usize
    }

    #[inline]
    fn field_list_get(&self, fl: FieldList, index: usize) -> Option<(FieldSym, IdList)> {
        let &(off, len) = self.field_spans.get(fl.0 as usize);
        if index < len as usize {
            Some(*self.field_pool.get(off as usize + index))
        } else {
            None
        }
    }

    fn compute_node_meta(&self, node: IdNode) -> (u64, u8) {
        match node {
            IdNode::Var(_) => (0, FLAG_HAS_VAR),
            IdNode::Rigid(_) | IdNode::RowEmpty | IdNode::Error => (0, 0),
            IdNode::Gen(i) => (1u64 << i.min(63), 0),
            IdNode::Con(_, args) => (self.list_gen_mask(args), self.list_flags(args)),
            IdNode::Tuple(elems) => {
                let mut flags = self.list_flags(elems);
                if self.list_len(elems) == 0 {
                    flags |= FLAG_NON_NORMAL;
                }
                (self.list_gen_mask(elems), flags)
            }
            IdNode::Fn(params, ret) => (
                self.list_gen_mask(params) | self.node_gen_mask(ret),
                self.list_flags(params) | self.node_flags(ret),
            ),
            IdNode::FnWithRow(params, ret, eff) => (
                self.list_gen_mask(params) | self.node_gen_mask(ret) | self.node_gen_mask(eff),
                self.list_flags(params)
                    | self.node_flags(ret)
                    | self.node_flags(eff)
                    | FLAG_NON_NORMAL,
            ),
            IdNode::Record(row) => (self.node_gen_mask(row), self.node_flags(row)),
            IdNode::RecordRow { fields, tail } => {
                let &(off, len) = self.field_spans.get(fields.0 as usize);
                let mut mask = self.node_gen_mask(tail);
                let mut flags = self.node_flags(tail) & FLAG_HAS_VAR;
                let mut prev_label: Option<&str> = None;
                for i in 0..len as usize {
                    let &(sym, flist) = self.field_pool.get(off as usize + i);
                    mask |= self.list_gen_mask(flist);
                    flags |= self.list_flags(flist);
                    let label = self.field_name_str(sym);
                    if !label.starts_with(FIELD_PREFIX) {
                        flags |= FLAG_NON_NORMAL;
                    }
                    if let Some(prev) = prev_label {
                        if prev > label {
                            flags |= FLAG_NON_NORMAL;
                        }
                    }
                    prev_label = Some(label);
                }
                (mask, flags)
            }
        }
    }

    fn intern_node(&mut self, node: IdNode) -> Result<IdTy, IdError> {
        let hash = self.hash_node(&node);
        if let Some(idx) = self.node_index.lookup(hash, |i| *self.nodes.get(i as usize) == node) {
            return Ok(self.make_id(idx));
        }
        let next_idx = self.nodes.len();
        self.check_cap(next_idx, 1)?;
        let (mask, flags) = self.compute_node_meta(node);
        self.node_index
            .ensure_capacity(next_idx + 1, |i| self.hasher.hash_one(self.nodes.get(i as usize)))?;
        let id = self.nodes.push(node) as u32;
        self.node_gen_masks.push(mask);
        self.node_flags.push(flags);
        self.node_index.insert_unique(hash, id);
        Ok(self.make_id(id))
    }

    fn intern_unit(&mut self) -> Result<IdTy, IdError> {
        self.intern_node(IdNode::Con(TyCon::Unit, IdList::EMPTY))
    }

    fn intern_list(&mut self, items: &[IdTy]) -> Result<IdList, IdError> {
        if items.is_empty() {
            return Ok(IdList::EMPTY);
        }
        for &id in items {
            self.check_id(id);
        }
        let hash = self.hash_id_slice(items);
        if let Some(slot_idx) = self.list_index.lookup(hash, |i| self.list_eq_slice(i, items)) {
            return Ok(self.make_list(slot_idx));
        }
        let next_slot = self.list_spans.len();
        // `IdList::EMPTY` occupies handle 0, so handle `next_slot + 1` requires
        // `next_slot + 2 <= cap` (i.e. handles stay strictly below `cap`).
        self.check_cap(next_slot + 1, 1)?;
        self.check_cap(self.list_pool.len(), items.len())?;

        let mut mask = 0u64;
        let mut flags = 0u8;
        for &id in items {
            mask |= self.node_gen_mask(id);
            flags |= self.node_flags(id);
        }

        let hasher = &self.hasher;
        let spans = &self.list_spans;
        let pool = &self.list_pool;
        self.list_index.ensure_capacity(next_slot + 1, |slot_idx| {
            let &(off, len) = spans.get(slot_idx as usize);
            let mut h = hasher.build_hasher();
            (len as usize).hash(&mut h);
            let start = off as usize;
            for i in 0..len as usize {
                pool.get(start + i).index.hash(&mut h);
            }
            h.finish()
        })?;

        let off = self.list_pool.extend_from_slice(items) as u32;
        let slot_idx = self.list_spans.push((off, items.len() as u32)) as u32;
        self.list_gen_masks.push(mask);
        self.list_flags.push(flags);
        self.list_index.insert_unique(hash, slot_idx);
        Ok(self.make_list(slot_idx))
    }

    fn intern_field_name(&mut self, name: &str) -> Result<FieldSym, IdError> {
        let hash = self.hash_str(name);
        if let Some(idx) =
            self.field_name_index.lookup(hash, |i| self.field_names.get(i as usize).as_ref() == name)
        {
            return Ok(FieldSym(idx));
        }
        let next_idx = self.field_names.len();
        self.check_cap(next_idx, 1)?;
        self.field_name_index.ensure_capacity(next_idx + 1, |i| {
            self.hasher.hash_one(self.field_names.get(i as usize).as_ref())
        })?;
        let boxed: Box<str> = name.into();
        self.field_name_bytes += boxed.len();
        let id = self.field_names.push(boxed) as u32;
        self.field_name_index.insert_unique(hash, id);
        Ok(FieldSym(id))
    }

    fn intern_field_list(&mut self, items: &[(FieldSym, IdList)]) -> Result<FieldList, IdError> {
        debug_assert!(!items.is_empty());
        let hash = self.hash_field_slice(items);
        if let Some(idx) = self.field_list_index.lookup(hash, |i| self.field_list_eq_slice(i, items))
        {
            return Ok(FieldList(idx));
        }
        let next_idx = self.field_spans.len();
        self.check_cap(next_idx, 1)?;
        self.check_cap(self.field_pool.len(), items.len())?;
        let hasher = &self.hasher;
        let spans = &self.field_spans;
        let pool = &self.field_pool;
        self.field_list_index.ensure_capacity(next_idx + 1, |i| {
            let &(off, len) = spans.get(i as usize);
            let mut h = hasher.build_hasher();
            (len as usize).hash(&mut h);
            let start = off as usize;
            for k in 0..len as usize {
                let &(sym, list) = pool.get(start + k);
                sym.0.hash(&mut h);
                list.index.hash(&mut h);
            }
            h.finish()
        })?;
        let off = self.field_pool.extend_from_slice(items) as u32;
        let id = self.field_spans.push((off, items.len() as u32)) as u32;
        self.field_list_index.insert_unique(hash, id);
        Ok(FieldList(id))
    }

    fn intern_ty_iter<'b, 'c>(
        &mut self,
        root: &'b Ty,
        rec_env: Option<(&'c HashMap<Ty, u32>, Option<IdList>)>,
        mut memo: Option<&mut HashMap<*const Ty, IdTy>>,
    ) -> Result<IdTy, IdError> {
        // Fast path for flat leaves and nullary constructors without allocating stacks.
        if let Some(m) = memo.as_deref() {
            if let Some(&id) = m.get(&(root as *const Ty)) {
                return Ok(id);
            }
        }
        if let Some(id) = self.try_intern_shallow_norm(root, rec_env)? {
            if let Some(m) = memo.as_deref_mut() {
                m.insert(root as *const Ty, id);
            }
            return Ok(id);
        }

        enum Frame<'b> {
            Enter(&'b Ty, Mode),
            BuildCon {
                src: &'b Ty,
                con: TyCon,
                count: usize,
                mode: Mode,
            },
            BuildTuple {
                src: &'b Ty,
                count: usize,
                mode: Mode,
            },
            BuildFn {
                src: &'b Ty,
                param_count: usize,
                with_row: bool,
                mode: Mode,
            },
            BuildRecord {
                src: &'b Ty,
                mode: Mode,
            },
            BuildRowNorm {
                src: &'b Ty,
                labels: Vec<FieldSym>,
                arg_counts: Vec<usize>,
            },
            BuildRowRaw {
                labels: Vec<FieldSym>,
                arg_counts: Vec<usize>,
            },
        }

        let mut stack: Vec<Frame<'b>> = vec![Frame::Enter(root, Mode::Norm)];
        let mut vals: Vec<IdTy> = Vec::new();

        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(ty, mode) => {
                    if mode == Mode::Norm {
                        if let Some(m) = memo.as_deref() {
                            if let Some(&id) = m.get(&(ty as *const Ty)) {
                                vals.push(id);
                                continue;
                            }
                        }
                    }

                    if let Some((gen_map, decl_args)) = rec_env {
                        let param_idx = match ty {
                            Ty::Gen(i) => Some(*i),
                            Ty::Var(_) | Ty::Rigid(_) => gen_map.get(ty).copied(),
                            _ => None,
                        };
                        if let Some(i) = param_idx {
                            match decl_args {
                                None => {
                                    let id = self.intern_node(IdNode::Gen(i))?;
                                    if mode == Mode::Norm {
                                        if let Some(m) = memo.as_deref_mut() {
                                            m.insert(ty as *const Ty, id);
                                        }
                                    }
                                    vals.push(id);
                                    continue;
                                }
                                Some(decl_list) => {
                                    if let Some(repl) = self.list_get(decl_list, i as usize) {
                                        let id = if mode == Mode::Norm && self.node_non_normal(repl)
                                        {
                                            self.normalize_id_iter(repl)?
                                        } else {
                                            repl
                                        };
                                        if mode == Mode::Norm {
                                            if let Some(m) = memo.as_deref_mut() {
                                                m.insert(ty, id);
                                            }
                                        }
                                        vals.push(id);
                                        continue;
                                    }
                                    // Missing declaration slot keeps the original leaf unchanged.
                                }
                            }
                        }
                    }

                    match ty {
                        Ty::Var(v) => {
                            let id = self.intern_node(IdNode::Var(*v))?;
                            if mode == Mode::Norm {
                                if let Some(m) = memo.as_deref_mut() {
                                    m.insert(ty as *const Ty, id);
                                }
                            }
                            vals.push(id);
                        }
                        Ty::Rigid(r) => {
                            let id = self.intern_node(IdNode::Rigid(*r))?;
                            if mode == Mode::Norm {
                                if let Some(m) = memo.as_deref_mut() {
                                    m.insert(ty as *const Ty, id);
                                }
                            }
                            vals.push(id);
                        }
                        Ty::Gen(g) => {
                            let id = self.intern_node(IdNode::Gen(*g))?;
                            if mode == Mode::Norm {
                                if let Some(m) = memo.as_deref_mut() {
                                    m.insert(ty as *const Ty, id);
                                }
                            }
                            vals.push(id);
                        }
                        Ty::RowEmpty => {
                            let id = self.intern_node(IdNode::RowEmpty)?;
                            if mode == Mode::Norm {
                                if let Some(m) = memo.as_deref_mut() {
                                    m.insert(ty as *const Ty, id);
                                }
                            }
                            vals.push(id);
                        }
                        Ty::Error => {
                            let id = self.intern_node(IdNode::Error)?;
                            if mode == Mode::Norm {
                                if let Some(m) = memo.as_deref_mut() {
                                    m.insert(ty as *const Ty, id);
                                }
                            }
                            vals.push(id);
                        }
                        Ty::Tuple(ts) if ts.is_empty() && mode == Mode::Norm => {
                            let id = self.intern_unit()?;
                            if let Some(m) = memo.as_deref_mut() {
                                m.insert(ty as *const Ty, id);
                            }
                            vals.push(id);
                        }
                        Ty::Tuple(ts) => {
                            stack.push(Frame::BuildTuple { src: ty, count: ts.len(), mode });
                            for t in ts.iter().rev() {
                                stack.push(Frame::Enter(t, mode));
                            }
                        }
                        Ty::Con(c, args) => {
                            stack.push(Frame::BuildCon {
                                src: ty,
                                con: *c,
                                count: args.len(),
                                mode,
                            });
                            for a in args.iter().rev() {
                                stack.push(Frame::Enter(a, mode));
                            }
                        }
                        Ty::Fn(ps, ret, eff) => match mode {
                            Mode::Norm => {
                                stack.push(Frame::BuildFn {
                                    src: ty,
                                    param_count: ps.len(),
                                    with_row: false,
                                    mode,
                                });
                                stack.push(Frame::Enter(ret, Mode::Norm));
                                for p in ps.iter().rev() {
                                    stack.push(Frame::Enter(p, Mode::Norm));
                                }
                            }
                            Mode::Raw => {
                                stack.push(Frame::BuildFn {
                                    src: ty,
                                    param_count: ps.len(),
                                    with_row: true,
                                    mode,
                                });
                                stack.push(Frame::Enter(eff, Mode::Raw));
                                stack.push(Frame::Enter(ret, Mode::Raw));
                                for p in ps.iter().rev() {
                                    stack.push(Frame::Enter(p, Mode::Raw));
                                }
                            }
                        },
                        Ty::Record(row) => {
                            stack.push(Frame::BuildRecord { src: ty, mode });
                            stack.push(Frame::Enter(row, mode));
                        }
                        Ty::RowExt(..) => {
                            let (entries, tail) = split_row_ref(ty);
                            match mode {
                                Mode::Norm => {
                                    let mut kept: Vec<(FieldSym, &'b [Ty])> = Vec::new();
                                    for (l, a) in entries {
                                        if l.starts_with(FIELD_PREFIX) {
                                            let sym = self.intern_field_name(l)?;
                                            kept.push((sym, a));
                                        }
                                    }
                                    let labels: Vec<FieldSym> =
                                        kept.iter().map(|&(s, _)| s).collect();
                                    let arg_counts: Vec<usize> =
                                        kept.iter().map(|&(_, a)| a.len()).collect();
                                    stack.push(Frame::BuildRowNorm { src: ty, labels, arg_counts });
                                    stack.push(Frame::Enter(tail, Mode::Raw));
                                    for &(_, args) in kept.iter().rev() {
                                        for a in args.iter().rev() {
                                            stack.push(Frame::Enter(a, Mode::Norm));
                                        }
                                    }
                                }
                                Mode::Raw => {
                                    let mut labels = Vec::with_capacity(entries.len());
                                    let mut arg_counts = Vec::with_capacity(entries.len());
                                    for &(l, a) in &entries {
                                        labels.push(self.intern_field_name(l)?);
                                        arg_counts.push(a.len());
                                    }
                                    stack.push(Frame::BuildRowRaw { labels, arg_counts });
                                    stack.push(Frame::Enter(tail, Mode::Raw));
                                    for &(_, args) in entries.iter().rev() {
                                        for a in args.iter().rev() {
                                            stack.push(Frame::Enter(a, Mode::Raw));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Frame::BuildCon { src, con, count, mode } => {
                    let start = vals.len() - count;
                    let list = self.intern_list(&vals[start..])?;
                    vals.truncate(start);
                    let id = self.intern_node(IdNode::Con(con, list))?;
                    if mode == Mode::Norm {
                        if let Some(m) = memo.as_deref_mut() {
                            m.insert(src as *const Ty, id);
                        }
                    }
                    vals.push(id);
                }
                Frame::BuildTuple { src, count, mode } => {
                    let start = vals.len() - count;
                    let list = self.intern_list(&vals[start..])?;
                    vals.truncate(start);
                    let id = self.intern_node(IdNode::Tuple(list))?;
                    if mode == Mode::Norm {
                        if let Some(m) = memo.as_deref_mut() {
                            m.insert(src as *const Ty, id);
                        }
                    }
                    vals.push(id);
                }
                Frame::BuildFn { src, param_count, with_row, mode } => {
                    let eff = if with_row { Some(vals.pop().unwrap()) } else { None };
                    let ret = vals.pop().unwrap();
                    let start = vals.len() - param_count;
                    let params = self.intern_list(&vals[start..])?;
                    vals.truncate(start);
                    let node = match eff {
                        Some(e) if !matches!(self.node(e), IdNode::RowEmpty) => {
                            IdNode::FnWithRow(params, ret, e)
                        }
                        _ => IdNode::Fn(params, ret),
                    };
                    let id = self.intern_node(node)?;
                    if mode == Mode::Norm {
                        if let Some(m) = memo.as_deref_mut() {
                            m.insert(src as *const Ty, id);
                        }
                    }
                    vals.push(id);
                }
                Frame::BuildRecord { src, mode } => {
                    let row = vals.pop().unwrap();
                    let id = self.intern_node(IdNode::Record(row))?;
                    if mode == Mode::Norm {
                        if let Some(m) = memo.as_deref_mut() {
                            m.insert(src as *const Ty, id);
                        }
                    }
                    vals.push(id);
                }
                Frame::BuildRowNorm { src, labels, arg_counts } => {
                    let tail_id = vals.pop().unwrap();
                    let total_args: usize = arg_counts.iter().sum();
                    let start = vals.len() - total_args;
                    let mut fields: Vec<(FieldSym, IdList)> = Vec::with_capacity(labels.len());
                    let mut cursor = start;
                    for (sym, count) in labels.into_iter().zip(arg_counts) {
                        let list = self.intern_list(&vals[cursor..cursor + count])?;
                        cursor += count;
                        fields.push((sym, list));
                    }
                    vals.truncate(start);

                    let effective_tail = match self.node(tail_id) {
                        IdNode::RecordRow { fields: tail_fields, tail: final_tail } => {
                            let tail_len = self.field_list_len(tail_fields);
                            for i in 0..tail_len {
                                let (sym, flist) = self.field_list_get(tail_fields, i).unwrap();
                                if self.field_name_str(sym).starts_with(FIELD_PREFIX) {
                                    let norm_flist = if self.list_non_normal(flist) {
                                        self.normalize_list_iter(flist)?
                                    } else {
                                        flist
                                    };
                                    fields.push((sym, norm_flist));
                                }
                            }
                            final_tail
                        }
                        _ => tail_id,
                    };

                    let id = if fields.is_empty() {
                        effective_tail
                    } else {
                        fields.sort_by(|a, b| {
                            self.field_name_str(a.0).cmp(self.field_name_str(b.0))
                        });
                        let fl = self.intern_field_list(&fields)?;
                        self.intern_node(IdNode::RecordRow { fields: fl, tail: effective_tail })?
                    };
                    if let Some(m) = memo.as_deref_mut() {
                        m.insert(src as *const Ty, id);
                    }
                    vals.push(id);
                }
                Frame::BuildRowRaw { labels, arg_counts } => {
                    let tail_id = vals.pop().unwrap();
                    let total_args: usize = arg_counts.iter().sum();
                    let start = vals.len() - total_args;
                    let mut fields: Vec<(FieldSym, IdList)> = Vec::with_capacity(labels.len());
                    let mut cursor = start;
                    for (sym, count) in labels.into_iter().zip(arg_counts) {
                        let list = self.intern_list(&vals[cursor..cursor + count])?;
                        cursor += count;
                        fields.push((sym, list));
                    }
                    vals.truncate(start);

                    let effective_tail = match self.node(tail_id) {
                        IdNode::RecordRow { fields: tail_fields, tail: final_tail } => {
                            let tail_len = self.field_list_len(tail_fields);
                            for i in 0..tail_len {
                                fields.push(self.field_list_get(tail_fields, i).unwrap());
                            }
                            final_tail
                        }
                        _ => tail_id,
                    };

                    let fl = self.intern_field_list(&fields)?;
                    let id =
                        self.intern_node(IdNode::RecordRow { fields: fl, tail: effective_tail })?;
                    vals.push(id);
                }
            }
        }

        debug_assert_eq!(vals.len(), 1);
        Ok(vals.pop().unwrap())
    }

    /// Allocation-free fast path for leaves and 0-argument constructors.
    fn try_intern_shallow_norm(
        &mut self,
        ty: &Ty,
        rec_env: Option<(&HashMap<Ty, u32>, Option<IdList>)>,
    ) -> Result<Option<IdTy>, IdError> {
        if let Some((gen_map, decl_args)) = rec_env {
            let param_idx = match ty {
                Ty::Gen(i) => Some(*i),
                Ty::Var(_) | Ty::Rigid(_) => gen_map.get(ty).copied(),
                _ => None,
            };
            if let Some(i) = param_idx {
                return match decl_args {
                    None => Ok(Some(self.intern_node(IdNode::Gen(i))?)),
                    Some(decl_list) => match self.list_get(decl_list, i as usize) {
                        Some(repl) => {
                            let id = if self.node_non_normal(repl) {
                                self.normalize_id_iter(repl)?
                            } else {
                                repl
                            };
                            Ok(Some(id))
                        }
                        None => match ty {
                            Ty::Var(v) => Ok(Some(self.intern_node(IdNode::Var(*v))?)),
                            Ty::Rigid(r) => Ok(Some(self.intern_node(IdNode::Rigid(*r))?)),
                            Ty::Gen(g) => Ok(Some(self.intern_node(IdNode::Gen(*g))?)),
                            _ => Ok(None),
                        },
                    },
                };
            }
        }

        match ty {
            Ty::Var(v) => Ok(Some(self.intern_node(IdNode::Var(*v))?)),
            Ty::Rigid(r) => Ok(Some(self.intern_node(IdNode::Rigid(*r))?)),
            Ty::Gen(g) => Ok(Some(self.intern_node(IdNode::Gen(*g))?)),
            Ty::RowEmpty => Ok(Some(self.intern_node(IdNode::RowEmpty)?)),
            Ty::Error => Ok(Some(self.intern_node(IdNode::Error)?)),
            Ty::Tuple(ts) if ts.is_empty() => Ok(Some(self.intern_unit()?)),
            Ty::Con(c, args) if args.is_empty() => {
                Ok(Some(self.intern_node(IdNode::Con(*c, IdList::EMPTY))?))
            }
            _ => Ok(None),
        }
    }

    /// Normalize an existing [`IdTy`] iteratively to its canonical identity form,
    /// visiting each shared identity at most once.
    fn normalize_id_iter(&mut self, root: IdTy) -> Result<IdTy, IdError> {
        if !self.node_non_normal(root) {
            return Ok(root);
        }
        let mut memo: HashMap<IdTy, IdTy> = HashMap::new();
        self.normalize_id_with_memo(root, &mut memo)
    }

    fn normalize_id_with_memo(
        &mut self,
        root: IdTy,
        memo: &mut HashMap<IdTy, IdTy>,
    ) -> Result<IdTy, IdError> {
        if !self.node_non_normal(root) {
            return Ok(root);
        }
        if let Some(&out) = memo.get(&root) {
            return Ok(out);
        }

        enum Frame {
            Enter(IdTy),
            BuildCon(IdTy, TyCon, usize),
            BuildTuple(IdTy, usize),
            BuildFn(IdTy, usize),
            BuildRecord(IdTy),
            BuildRow {
                orig: IdTy,
                labels: Vec<FieldSym>,
                arg_counts: Vec<usize>,
                tail: IdTy,
            },
        }

        let mut stack = vec![Frame::Enter(root)];
        let mut vals: Vec<IdTy> = Vec::new();

        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(id) => {
                    if !self.node_non_normal(id) {
                        vals.push(id);
                        continue;
                    }
                    if let Some(&out) = memo.get(&id) {
                        vals.push(out);
                        continue;
                    }
                    match self.node(id) {
                        IdNode::Var(_)
                        | IdNode::Rigid(_)
                        | IdNode::Gen(_)
                        | IdNode::RowEmpty
                        | IdNode::Error => vals.push(id),
                        IdNode::Tuple(elems) => {
                            let len = self.list_len(elems);
                            if len == 0 {
                                let u = self.intern_unit()?;
                                memo.insert(id, u);
                                vals.push(u);
                            } else {
                                stack.push(Frame::BuildTuple(id, len));
                                for i in (0..len).rev() {
                                    stack.push(Frame::Enter(self.list_get(elems, i).unwrap()));
                                }
                            }
                        }
                        IdNode::Con(con, args) => {
                            let len = self.list_len(args);
                            stack.push(Frame::BuildCon(id, con, len));
                            for i in (0..len).rev() {
                                stack.push(Frame::Enter(self.list_get(args, i).unwrap()));
                            }
                        }
                        IdNode::Fn(params, ret) | IdNode::FnWithRow(params, ret, _) => {
                            let len = self.list_len(params);
                            stack.push(Frame::BuildFn(id, len));
                            stack.push(Frame::Enter(ret));
                            for i in (0..len).rev() {
                                stack.push(Frame::Enter(self.list_get(params, i).unwrap()));
                            }
                        }
                        IdNode::Record(row) => {
                            stack.push(Frame::BuildRecord(id));
                            stack.push(Frame::Enter(row));
                        }
                        IdNode::RecordRow { fields, tail } => {
                            let flen = self.field_list_len(fields);
                            let mut kept: Vec<(FieldSym, IdList)> = Vec::new();
                            for i in 0..flen {
                                let (sym, flist) = self.field_list_get(fields, i).unwrap();
                                if self.field_name_str(sym).starts_with(FIELD_PREFIX) {
                                    kept.push((sym, flist));
                                }
                            }
                            if kept.is_empty() {
                                // Final non-`RowExt` tail is preserved raw.
                                memo.insert(id, tail);
                                vals.push(tail);
                            } else {
                                let labels: Vec<FieldSym> = kept.iter().map(|&(s, _)| s).collect();
                                let arg_counts: Vec<usize> =
                                    kept.iter().map(|&(_, l)| self.list_len(l)).collect();
                                stack.push(Frame::BuildRow { orig: id, labels, arg_counts, tail });
                                for &(_, flist) in kept.iter().rev() {
                                    let alen = self.list_len(flist);
                                    for j in (0..alen).rev() {
                                        stack.push(Frame::Enter(self.list_get(flist, j).unwrap()));
                                    }
                                }
                            }
                        }
                    }
                }
                Frame::BuildCon(orig, con, count) => {
                    let start = vals.len() - count;
                    let list = self.intern_list(&vals[start..])?;
                    vals.truncate(start);
                    let out = self.intern_node(IdNode::Con(con, list))?;
                    memo.insert(orig, out);
                    vals.push(out);
                }
                Frame::BuildTuple(orig, count) => {
                    let start = vals.len() - count;
                    let list = self.intern_list(&vals[start..])?;
                    vals.truncate(start);
                    let out = self.intern_node(IdNode::Tuple(list))?;
                    memo.insert(orig, out);
                    vals.push(out);
                }
                Frame::BuildFn(orig, param_count) => {
                    let ret = vals.pop().unwrap();
                    let start = vals.len() - param_count;
                    let params = self.intern_list(&vals[start..])?;
                    vals.truncate(start);
                    let out = self.intern_node(IdNode::Fn(params, ret))?;
                    memo.insert(orig, out);
                    vals.push(out);
                }
                Frame::BuildRecord(orig) => {
                    let row = vals.pop().unwrap();
                    let out = self.intern_node(IdNode::Record(row))?;
                    memo.insert(orig, out);
                    vals.push(out);
                }
                Frame::BuildRow { orig, labels, arg_counts, tail } => {
                    let total: usize = arg_counts.iter().sum();
                    let start = vals.len() - total;
                    let mut fields: Vec<(FieldSym, IdList)> = Vec::with_capacity(labels.len());
                    let mut cursor = start;
                    for (sym, count) in labels.into_iter().zip(arg_counts) {
                        let flist = self.intern_list(&vals[cursor..cursor + count])?;
                        cursor += count;
                        fields.push((sym, flist));
                    }
                    vals.truncate(start);
                    fields
                        .sort_by(|a, b| self.field_name_str(a.0).cmp(self.field_name_str(b.0)));
                    let fl = self.intern_field_list(&fields)?;
                    let out = self.intern_node(IdNode::RecordRow { fields: fl, tail })?;
                    memo.insert(orig, out);
                    vals.push(out);
                }
            }
        }

        debug_assert_eq!(vals.len(), 1);
        Ok(vals.pop().unwrap())
    }

    fn normalize_list_iter(&mut self, list: IdList) -> Result<IdList, IdError> {
        if !self.list_non_normal(list) {
            return Ok(list);
        }
        let len = self.list_len(list);
        let mut memo: HashMap<IdTy, IdTy> = HashMap::new();
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let elem = self.list_get(list, i).unwrap();
            out.push(self.normalize_id_with_memo(elem, &mut memo)?);
        }
        self.intern_list(&out)
    }

    fn decode_iter(&self, root: IdTy) -> Ty {
        enum Frame {
            Enter(IdTy),
            BuildCon(TyCon, usize),
            BuildTuple(usize),
            BuildFn(usize, bool),
            BuildRecord,
            BuildRow {
                labels: Vec<String>,
                arg_counts: Vec<usize>,
            },
        }

        let mut stack = vec![Frame::Enter(root)];
        let mut vals: Vec<Ty> = Vec::new();

        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(id) => match self.node(id) {
                    IdNode::Var(v) => vals.push(Ty::Var(v)),
                    IdNode::Rigid(r) => vals.push(Ty::Rigid(r)),
                    IdNode::Gen(g) => vals.push(Ty::Gen(g)),
                    IdNode::RowEmpty => vals.push(Ty::RowEmpty),
                    IdNode::Error => vals.push(Ty::Error),
                    IdNode::Con(con, args) => {
                        let len = self.list_len(args);
                        stack.push(Frame::BuildCon(con, len));
                        for i in (0..len).rev() {
                            stack.push(Frame::Enter(self.list_get(args, i).unwrap()));
                        }
                    }
                    IdNode::Tuple(elems) => {
                        let len = self.list_len(elems);
                        stack.push(Frame::BuildTuple(len));
                        for i in (0..len).rev() {
                            stack.push(Frame::Enter(self.list_get(elems, i).unwrap()));
                        }
                    }
                    IdNode::Fn(params, ret) => {
                        let len = self.list_len(params);
                        stack.push(Frame::BuildFn(len, false));
                        stack.push(Frame::Enter(ret));
                        for i in (0..len).rev() {
                            stack.push(Frame::Enter(self.list_get(params, i).unwrap()));
                        }
                    }
                    IdNode::FnWithRow(params, ret, eff) => {
                        let len = self.list_len(params);
                        stack.push(Frame::BuildFn(len, true));
                        stack.push(Frame::Enter(eff));
                        stack.push(Frame::Enter(ret));
                        for i in (0..len).rev() {
                            stack.push(Frame::Enter(self.list_get(params, i).unwrap()));
                        }
                    }
                    IdNode::Record(row) => {
                        stack.push(Frame::BuildRecord);
                        stack.push(Frame::Enter(row));
                    }
                    IdNode::RecordRow { fields, tail } => {
                        let flen = self.field_list_len(fields);
                        let mut labels = Vec::with_capacity(flen);
                        let mut arg_counts = Vec::with_capacity(flen);
                        for i in 0..flen {
                            let (sym, flist) = self.field_list_get(fields, i).unwrap();
                            labels.push(self.field_name_str(sym).to_owned());
                            arg_counts.push(self.list_len(flist));
                        }
                        stack.push(Frame::BuildRow { labels, arg_counts });
                        stack.push(Frame::Enter(tail));
                        for i in (0..flen).rev() {
                            let (_, flist) = self.field_list_get(fields, i).unwrap();
                            let alen = self.list_len(flist);
                            for j in (0..alen).rev() {
                                stack.push(Frame::Enter(self.list_get(flist, j).unwrap()));
                            }
                        }
                    }
                },
                Frame::BuildCon(con, count) => {
                    let start = vals.len() - count;
                    let args = vals.split_off(start);
                    vals.push(Ty::Con(con, args));
                }
                Frame::BuildTuple(count) => {
                    let start = vals.len() - count;
                    let elems = vals.split_off(start);
                    vals.push(Ty::Tuple(elems));
                }
                Frame::BuildFn(param_count, with_row) => {
                    let eff = if with_row { vals.pop().unwrap() } else { Ty::RowEmpty };
                    let ret = vals.pop().unwrap();
                    let start = vals.len() - param_count;
                    let params = vals.split_off(start);
                    vals.push(Ty::Fn(params, Box::new(ret), Box::new(eff)));
                }
                Frame::BuildRecord => {
                    let row = vals.pop().unwrap();
                    vals.push(Ty::Record(Box::new(row)));
                }
                Frame::BuildRow { labels, arg_counts } => {
                    let tail = vals.pop().unwrap();
                    let total: usize = arg_counts.iter().sum();
                    let start = vals.len() - total;
                    let mut all_args = vals.split_off(start).into_iter();
                    let mut rows = Vec::with_capacity(labels.len());
                    for (label, count) in labels.into_iter().zip(arg_counts) {
                        let args: Vec<Ty> = all_args.by_ref().take(count).collect();
                        rows.push((label, args));
                    }
                    vals.push(Ty::row(rows, tail));
                }
            }
        }

        debug_assert_eq!(vals.len(), 1);
        vals.pop().unwrap()
    }
}

/// Pass-owned interning table for normalized type identities.
#[derive(Clone)]
pub struct IdTable(Rc<RefCell<IdTableInner>>);

impl Default for IdTable {
    fn default() -> Self {
        Self::new()
    }
}

impl IdTable {
    /// Create a new table with the maximum `u32` capacity (`u32::MAX`).
    pub fn new() -> Self {
        Self::with_cap(u32::MAX)
    }

    /// Create a new table capped at `cap` entries per namespace.
    pub fn with_cap(cap: u32) -> Self {
        Self(Rc::new(RefCell::new(IdTableInner::new(cap))))
    }

    /// Intern the canonical identity of `ty` (effects erased from function
    /// types, `()` as `Unit`, record fields kept and stably sorted by label).
    pub fn intern_identity(&self, ty: &Ty) -> Result<IdTy, IdError> {
        self.0.borrow_mut().intern_ty_iter(ty, None, None)
    }

    /// Intern each element of `tys` with [`Self::intern_identity`] and return
    /// their [`IdList`].
    pub fn intern_identity_list(&self, tys: &[Ty]) -> Result<IdList, IdError> {
        let mut inner = self.0.borrow_mut();
        if tys.is_empty() {
            return Ok(IdList::EMPTY);
        }
        let mut ids = Vec::with_capacity(tys.len());
        for t in tys {
            ids.push(inner.intern_ty_iter(t, None, None)?);
        }
        inner.intern_list(&ids)
    }

    /// Intern the recorded identity of `ty` under `gen_map` and optional
    /// declaration arguments `decl_args`, without an address memo.
    pub fn intern_recorded(
        &self,
        ty: &Ty,
        gen_map: &HashMap<Ty, u32>,
        decl_args: Option<IdList>,
    ) -> Result<IdTy, IdError> {
        self.0.borrow_mut().intern_ty_iter(ty, Some((gen_map, decl_args)), None)
    }

    /// Open a scoped address memo tied to this table, the lifetime of `root`,
    /// and one fixed `(gen_map, decl_args)` context.
    pub fn memo_for_ty<'t, 'b, 'c>(
        &'t self,
        _root: &'b Ty,
        gen_map: &'c HashMap<Ty, u32>,
        decl_args: Option<IdList>,
    ) -> QualMemo<'t, 'b, 'c> {
        QualMemo { table: self, gen_map, decl_args, map: HashMap::new(), _pin: PhantomData }
    }

    /// Open a scoped address memo tied to this table, the lifetime of `roots`,
    /// and one fixed `(gen_map, decl_args)` context.
    pub fn memo_for_slice<'t, 'b, 'c>(
        &'t self,
        _roots: &'b [Ty],
        gen_map: &'c HashMap<Ty, u32>,
        decl_args: Option<IdList>,
    ) -> QualMemo<'t, 'b, 'c> {
        QualMemo { table: self, gen_map, decl_args, map: HashMap::new(), _pin: PhantomData }
    }

    /// Open a per-copy simultaneous substitution session tied to this table and
    /// parameter map `env`.
    pub fn subst_session<'t, 'e>(&'t self, env: &'e HashMap<u32, IdTy>) -> SubstSession<'t, 'e> {
        let mut env_mask = 0u64;
        for &idx in env.keys() {
            env_mask |= 1u64 << idx.min(63);
        }
        SubstSession {
            table: self,
            env,
            env_mask,
            norm_memo: HashMap::new(),
            raw_memo: HashMap::new(),
            list_memo: HashMap::new(),
            scratch: Vec::new(),
        }
    }

    /// Intern a slice of already-interned [`IdTy`] handles.
    pub fn intern_list(&self, items: &[IdTy]) -> Result<IdList, IdError> {
        self.0.borrow_mut().intern_list(items)
    }

    /// Intern `Ty::Gen(idx)`.
    pub fn intern_gen(&self, idx: u32) -> Result<IdTy, IdError> {
        self.0.borrow_mut().intern_node(IdNode::Gen(idx))
    }

    /// Intern `Ty::unit()` (`TyCon::Unit` with empty argument list).
    pub fn intern_unit(&self) -> Result<IdTy, IdError> {
        self.0.borrow_mut().intern_unit()
    }

    /// Intern the list `[Gen(0), ..., Gen(count - 1)]`.
    pub fn intern_gen_range(&self, count: u32) -> Result<IdList, IdError> {
        let mut inner = self.0.borrow_mut();
        if count == 0 {
            return Ok(IdList::EMPTY);
        }
        let mut ids = Vec::with_capacity(count as usize);
        for i in 0..count {
            ids.push(inner.intern_node(IdNode::Gen(i))?);
        }
        inner.intern_list(&ids)
    }

    /// Intern a sub-range `start..end` of `list`, returning [`IdError::OutOfBounds`]
    /// if `start > end` or `end > list_len(list)`.
    pub fn list_subslice(
        &self,
        list: IdList,
        start: usize,
        end: usize,
    ) -> Result<IdList, IdError> {
        let mut inner = self.0.borrow_mut();
        let len = inner.list_len(list);
        if start > end || end > len {
            return Err(IdError::OutOfBounds);
        }
        if start == 0 && end == len {
            return Ok(list);
        }
        if start == end {
            return Ok(IdList::EMPTY);
        }
        let mut buf = Vec::with_capacity(end - start);
        for i in start..end {
            buf.push(inner.list_get(list, i).unwrap());
        }
        inner.intern_list(&buf)
    }

    /// Intern `prefix` followed by `suffix`.
    pub fn list_concat(&self, prefix: IdList, suffix: &[IdTy]) -> Result<IdList, IdError> {
        if suffix.is_empty() {
            return Ok(prefix);
        }
        let mut inner = self.0.borrow_mut();
        let plen = inner.list_len(prefix);
        let mut buf = Vec::with_capacity(plen + suffix.len());
        for i in 0..plen {
            buf.push(inner.list_get(prefix, i).unwrap());
        }
        buf.extend_from_slice(suffix);
        inner.intern_list(&buf)
    }

    /// Intern `prefix` followed by `tail[tail_start..]`, returning
    /// [`IdError::OutOfBounds`] if `tail_start > list_len(tail)`.
    pub fn list_concat_prefix_and_tail(
        &self,
        prefix: &[IdTy],
        tail: IdList,
        tail_start: usize,
    ) -> Result<IdList, IdError> {
        let mut inner = self.0.borrow_mut();
        let tlen = inner.list_len(tail);
        if tail_start > tlen {
            return Err(IdError::OutOfBounds);
        }
        if prefix.is_empty() && tail_start == 0 {
            return Ok(tail);
        }
        let mut buf = Vec::with_capacity(prefix.len() + (tlen - tail_start));
        buf.extend_from_slice(prefix);
        for i in tail_start..tlen {
            buf.push(inner.list_get(tail, i).unwrap());
        }
        inner.intern_list(&buf)
    }

    /// Read the [`IdNode`] for `id`.
    pub fn node(&self, id: IdTy) -> IdNode {
        self.0.borrow().node(id)
    }

    /// Whether `id` contains an unsettled unification variable (`Ty::Var`).
    pub fn node_has_var(&self, id: IdTy) -> bool {
        self.0.borrow().node_has_var(id)
    }

    /// Number of elements in `list`.
    pub fn list_len(&self, list: IdList) -> usize {
        self.0.borrow().list_len(list)
    }

    /// Element at `index` in `list`, or `None` if out of bounds.
    pub fn list_get(&self, list: IdList, index: usize) -> Option<IdTy> {
        self.0.borrow().list_get(list, index)
    }

    /// Whether any element of `list` contains an unsettled unification variable.
    pub fn list_has_var(&self, list: IdList) -> bool {
        self.0.borrow().list_has_var(list)
    }

    /// Copy the handles of `list` into a fresh `Vec`.
    pub fn list_to_vec(&self, list: IdList) -> Vec<IdTy> {
        let inner = self.0.borrow();
        let len = inner.list_len(list);
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(inner.list_get(list, i).unwrap());
        }
        out
    }

    /// If `id` is a tuple node, return its arity; otherwise `None`.
    pub fn tuple_len(&self, id: IdTy) -> Option<usize> {
        let inner = self.0.borrow();
        match inner.node(id) {
            IdNode::Tuple(elems) => Some(inner.list_len(elems)),
            _ => None,
        }
    }

    /// Copy the interned label string for `sym`.
    pub fn field_name(&self, sym: FieldSym) -> String {
        self.0.borrow().field_name_str(sym).to_owned()
    }

    /// Number of `(FieldSym, IdList)` entries in `fields`.
    pub fn field_list_len(&self, fields: FieldList) -> usize {
        self.0.borrow().field_list_len(fields)
    }

    /// Entry at `index` in `fields`, or `None` if out of bounds.
    pub fn field_list_get(&self, fields: FieldList, index: usize) -> Option<(FieldSym, IdList)> {
        self.0.borrow().field_list_get(fields, index)
    }

    /// Inspect a [`TyView`] as a constructor `(TyCon, arity)`.
    pub fn view_con<'a>(&self, view: TyView<'a>) -> Option<(TyCon, usize)> {
        match view {
            TyView::Raw(Ty::Con(c, a)) => Some((*c, a.len())),
            TyView::Raw(_) => None,
            TyView::Interned(id) => {
                let inner = self.0.borrow();
                match inner.node(id) {
                    IdNode::Con(c, a) => Some((c, inner.list_len(a))),
                    _ => None,
                }
            }
        }
    }

    /// Inspect the `index`-th argument of a constructor [`TyView`].
    pub fn view_con_arg<'a>(&self, view: TyView<'a>, index: usize) -> Option<TyView<'a>> {
        match view {
            TyView::Raw(Ty::Con(_, a)) => a.get(index).map(TyView::Raw),
            TyView::Raw(_) => None,
            TyView::Interned(id) => {
                let inner = self.0.borrow();
                match inner.node(id) {
                    IdNode::Con(_, a) => inner.list_get(a, index).map(TyView::Interned),
                    _ => None,
                }
            }
        }
    }

    /// Whether `view` denotes `Unit` or the empty tuple `()`.
    pub fn view_is_unit<'a>(&self, view: TyView<'a>) -> bool {
        self.view_is_empty_con(view, TyCon::Unit)
    }

    /// Whether `view` denotes nullary constructor `con` (treating `()` as `Unit`).
    pub fn view_is_empty_con<'a>(&self, view: TyView<'a>, con: TyCon) -> bool {
        match view {
            TyView::Raw(Ty::Con(c, a)) => *c == con && a.is_empty(),
            TyView::Raw(Ty::Tuple(ts)) => con == TyCon::Unit && ts.is_empty(),
            TyView::Raw(_) => false,
            TyView::Interned(id) => {
                let inner = self.0.borrow();
                match inner.node(id) {
                    IdNode::Con(c, a) => c == con && inner.list_len(a) == 0,
                    IdNode::Tuple(ts) => con == TyCon::Unit && inner.list_len(ts) == 0,
                    _ => false,
                }
            }
        }
    }

    /// If `view` is a tuple, return its element count.
    pub fn view_tuple_len<'a>(&self, view: TyView<'a>) -> Option<usize> {
        match view {
            TyView::Raw(Ty::Tuple(ts)) => Some(ts.len()),
            TyView::Raw(_) => None,
            TyView::Interned(id) => self.tuple_len(id),
        }
    }

    /// Inspect the `index`-th element of a tuple [`TyView`].
    pub fn view_tuple_item<'a>(&self, view: TyView<'a>, index: usize) -> Option<TyView<'a>> {
        match view {
            TyView::Raw(Ty::Tuple(ts)) => ts.get(index).map(TyView::Raw),
            TyView::Raw(_) => None,
            TyView::Interned(id) => {
                let inner = self.0.borrow();
                match inner.node(id) {
                    IdNode::Tuple(ts) => inner.list_get(ts, index).map(TyView::Interned),
                    _ => None,
                }
            }
        }
    }

    /// If `view` is a function type, return `(param_count, return_view)`.
    pub fn view_fn<'a>(&self, view: TyView<'a>) -> Option<(usize, TyView<'a>)> {
        match view {
            TyView::Raw(Ty::Fn(ps, ret, _)) => Some((ps.len(), TyView::Raw(ret.as_ref()))),
            TyView::Raw(_) => None,
            TyView::Interned(id) => {
                let inner = self.0.borrow();
                match inner.node(id) {
                    IdNode::Fn(ps, ret) | IdNode::FnWithRow(ps, ret, _) => {
                        Some((inner.list_len(ps), TyView::Interned(ret)))
                    }
                    _ => None,
                }
            }
        }
    }

    /// Inspect the `index`-th parameter of a function [`TyView`].
    pub fn view_fn_param<'a>(&self, view: TyView<'a>, index: usize) -> Option<TyView<'a>> {
        match view {
            TyView::Raw(Ty::Fn(ps, _, _)) => ps.get(index).map(TyView::Raw),
            TyView::Raw(_) => None,
            TyView::Interned(id) => {
                let inner = self.0.borrow();
                match inner.node(id) {
                    IdNode::Fn(ps, _) | IdNode::FnWithRow(ps, _, _) => {
                        inner.list_get(ps, index).map(TyView::Interned)
                    }
                    _ => None,
                }
            }
        }
    }

    /// Unwrap a record [`TyView`] into its inner row [`TyView`].
    pub fn view_record_row<'a>(&self, view: TyView<'a>) -> Option<TyView<'a>> {
        match view {
            TyView::Raw(Ty::Record(r)) => Some(TyView::Raw(r.as_ref())),
            TyView::Raw(_) => None,
            TyView::Interned(id) => match self.0.borrow().node(id) {
                IdNode::Record(r) => Some(TyView::Interned(r)),
                _ => None,
            },
        }
    }

    /// Whether `view` is a plain record tail (`RowEmpty`, `Var`, or `Rigid`).
    pub fn view_is_plain_record_tail<'a>(&self, view: TyView<'a>) -> bool {
        match view {
            TyView::Raw(ty) => matches!(ty, Ty::RowEmpty | Ty::Var(_) | Ty::Rigid(_)),
            TyView::Interned(id) => matches!(
                self.0.borrow().node(id),
                IdNode::RowEmpty | IdNode::Var(_) | IdNode::Rigid(_)
            ),
        }
    }

    /// Flatten a row [`TyView`] into `(label, args)` entries and its non-row tail.
    pub fn view_row_fields<'a>(
        &self,
        view: TyView<'a>,
    ) -> (Vec<(String, Vec<TyView<'a>>)>, TyView<'a>) {
        match view {
            TyView::Raw(ty) => {
                let (entries, tail) = split_row_ref(ty);
                let out = entries
                    .into_iter()
                    .map(|(l, a)| (l.to_owned(), a.iter().map(TyView::Raw).collect()))
                    .collect();
                (out, TyView::Raw(tail))
            }
            TyView::Interned(id) => {
                let inner = self.0.borrow();
                match inner.node(id) {
                    IdNode::RecordRow { fields, tail } => {
                        let flen = inner.field_list_len(fields);
                        let mut out = Vec::with_capacity(flen);
                        for i in 0..flen {
                            let (sym, flist) = inner.field_list_get(fields, i).unwrap();
                            let alen = inner.list_len(flist);
                            let mut args = Vec::with_capacity(alen);
                            for j in 0..alen {
                                args.push(TyView::Interned(inner.list_get(flist, j).unwrap()));
                            }
                            out.push((inner.field_name_str(sym).to_owned(), args));
                        }
                        (out, TyView::Interned(tail))
                    }
                    _ => (Vec::new(), TyView::Interned(id)),
                }
            }
        }
    }

    /// Decode an interned [`IdTy`] back into an owned [`Ty`] iteratively.
    pub fn decode(&self, id: IdTy) -> Ty {
        self.0.borrow().decode_iter(id)
    }

    /// Decode an interned [`IdList`] back into a `Vec<Ty>` iteratively.
    pub fn decode_list(&self, list: IdList) -> Vec<Ty> {
        let inner = self.0.borrow();
        let len = inner.list_len(list);
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(inner.decode_iter(inner.list_get(list, i).unwrap()));
        }
        out
    }

    /// Return entry counts, index capacities, and kept bytes.
    pub fn stats(&self) -> TableStats {
        let inner = self.0.borrow();
        TableStats {
            nodes: inner.nodes.len(),
            lists: inner.list_spans.len() + 1,
            list_pool_elems: inner.list_pool.len(),
            field_names: inner.field_names.len(),
            field_lists: inner.field_spans.len(),
            field_pool_elems: inner.field_pool.len(),
            node_index_cap: inner.node_index.cap(),
            list_index_cap: inner.list_index.cap(),
            field_name_index_cap: inner.field_name_index.cap(),
            field_list_index_cap: inner.field_list_index.cap(),
            kept_bytes: inner.kept_bytes(),
        }
    }

    /// Exact heap bytes currently retained by this table (computed on demand).
    pub fn kept_bytes(&self) -> usize {
        self.0.borrow().kept_bytes()
    }

    /// Raw address of the backing block slot storing `id` (used to confirm
    /// arena blocks never move across subsequent insertions).
    pub fn node_slot_ptr(&self, id: IdTy) -> *const IdNode {
        let inner = self.0.borrow();
        inner.check_id(id);
        inner.nodes.get(id.index as usize) as *const IdNode
    }
}

/// Scoped address memo tied to one [`IdTable`], one immutable type borrow `'b`,
/// and one fixed `(gen_map, decl_args)` context `'c`.
pub struct QualMemo<'t, 'b, 'c> {
    table: &'t IdTable,
    gen_map: &'c HashMap<Ty, u32>,
    decl_args: Option<IdList>,
    map: HashMap<*const Ty, IdTy>,
    _pin: PhantomData<&'b Ty>,
}

impl<'t, 'b, 'c> QualMemo<'t, 'b, 'c> {
    /// Intern the recorded identity of `ty` in this memo's owning table and
    /// fixed context, reusing cached entries for addresses within `'b`.
    pub fn intern_recorded(&mut self, ty: &'b Ty) -> Result<IdTy, IdError> {
        self.table
            .0
            .borrow_mut()
            .intern_ty_iter(ty, Some((self.gen_map, self.decl_args)), Some(&mut self.map))
    }

    /// Look up a cached identity for `ty` inside this memo's borrow scope.
    #[inline]
    pub fn get(&self, ty: &'b Ty) -> Option<IdTy> {
        self.map.get(&(ty as *const Ty)).copied()
    }

    /// Parameter map bound to this memo.
    #[inline]
    pub fn gen_map(&self) -> &'c HashMap<Ty, u32> {
        self.gen_map
    }

    /// Declaration arguments bound to this memo.
    #[inline]
    pub fn decl_args(&self) -> Option<IdList> {
        self.decl_args
    }

    /// Number of cached type addresses in this memo.
    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether this memo has no cached entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// Per-copy simultaneous substitution session tied to one [`IdTable`] and one
/// parameter map `env`.
///
/// Caches substituted nodes and lists for the duration of one logical copy and
/// drops them once the copy ends. Uses a 64-bit conservative parameter skip
/// mask where bits `0..62` track `Gen(0)..Gen(62)` and bit `63` tracks any
/// `Gen(i)` with `i >= 63` (always scanned when both subtree and `env` set it).
pub struct SubstSession<'t, 'e> {
    table: &'t IdTable,
    env: &'e HashMap<u32, IdTy>,
    env_mask: u64,
    norm_memo: HashMap<IdTy, (IdTy, bool)>,
    raw_memo: HashMap<IdTy, (IdTy, bool)>,
    list_memo: HashMap<IdList, (IdList, bool)>,
    scratch: Vec<IdTy>,
}

impl<'t, 'e> SubstSession<'t, 'e> {
    /// Precomputed 64-bit parameter mask for `env`.
    #[inline]
    pub fn env_mask(&self) -> u64 {
        self.env_mask
    }

    /// Current cached entry counts `(norm_nodes, lists)`.
    #[inline]
    pub fn memo_len(&self) -> (usize, usize) {
        (self.norm_memo.len(), self.list_memo.len())
    }

    /// Simultaneously substitute `env` into `list`. Returns `list` unchanged
    /// when no `Gen(i)` in `list` is present in `env`.
    pub fn instantiate_list(&mut self, list: IdList) -> Result<IdList, IdError> {
        if self.env.is_empty() || list.is_empty() {
            return Ok(list);
        }
        let mut inner = self.table.0.borrow_mut();
        if (inner.list_gen_mask(list) & self.env_mask) == 0 {
            return Ok(list);
        }
        if let Some(&(out, replaced)) = self.list_memo.get(&list) {
            return Ok(if replaced { out } else { list });
        }
        let len = inner.list_len(list);
        let mut results = Vec::with_capacity(len);
        let mut any_replaced = false;
        for i in 0..len {
            let elem = inner.list_get(list, i).unwrap();
            let (out, rep) = self.subst_iter(&mut inner, elem, Mode::Norm)?;
            any_replaced |= rep;
            results.push(out);
        }
        if !any_replaced {
            self.list_memo.insert(list, (list, false));
            return Ok(list);
        }
        let out_list = inner.intern_list(&results)?;
        self.list_memo.insert(list, (out_list, true));
        Ok(out_list)
    }

    /// Simultaneously substitute `env` into a single [`IdTy`]. Returns `id`
    /// unchanged when no `Gen(i)` in `id` is present in `env`.
    pub fn instantiate_ty(&mut self, id: IdTy) -> Result<IdTy, IdError> {
        if self.env.is_empty() {
            return Ok(id);
        }
        let mut inner = self.table.0.borrow_mut();
        if (inner.node_gen_mask(id) & self.env_mask) == 0 {
            return Ok(id);
        }
        let (out, replaced) = self.subst_iter(&mut inner, id, Mode::Norm)?;
        Ok(if replaced { out } else { id })
    }

    /// Whether `root` contains any `Gen(i)` key present in `self.env` (iterative,
    /// visiting each shared identity at most once).
    fn has_matching_gen_iter(&self, inner: &IdTableInner, root: IdTy) -> bool {
        if (inner.node_gen_mask(root) & self.env_mask) == 0 {
            return false;
        }
        let mut visited = HashSet::new();
        self.has_matching_gen_with_visited(inner, root, &mut visited)
    }

    fn has_matching_gen_with_visited(
        &self,
        inner: &IdTableInner,
        root: IdTy,
        visited: &mut HashSet<IdTy>,
    ) -> bool {
        if (inner.node_gen_mask(root) & self.env_mask) == 0 || !visited.insert(root) {
            return false;
        }
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            match inner.node(id) {
                IdNode::Gen(i) => {
                    if self.env.contains_key(&i) {
                        return true;
                    }
                }
                IdNode::Var(_) | IdNode::Rigid(_) | IdNode::RowEmpty | IdNode::Error => {}
                IdNode::Con(_, args) | IdNode::Tuple(args) => {
                    if (inner.list_gen_mask(args) & self.env_mask) != 0 {
                        let len = inner.list_len(args);
                        for i in 0..len {
                            let child = inner.list_get(args, i).unwrap();
                            if (inner.node_gen_mask(child) & self.env_mask) != 0
                                && visited.insert(child)
                            {
                                stack.push(child);
                            }
                        }
                    }
                }
                IdNode::Fn(params, ret) => {
                    if (inner.node_gen_mask(ret) & self.env_mask) != 0 && visited.insert(ret) {
                        stack.push(ret);
                    }
                    if (inner.list_gen_mask(params) & self.env_mask) != 0 {
                        let len = inner.list_len(params);
                        for i in 0..len {
                            let child = inner.list_get(params, i).unwrap();
                            if (inner.node_gen_mask(child) & self.env_mask) != 0
                                && visited.insert(child)
                            {
                                stack.push(child);
                            }
                        }
                    }
                }
                IdNode::FnWithRow(params, ret, eff) => {
                    if (inner.node_gen_mask(eff) & self.env_mask) != 0 && visited.insert(eff) {
                        stack.push(eff);
                    }
                    if (inner.node_gen_mask(ret) & self.env_mask) != 0 && visited.insert(ret) {
                        stack.push(ret);
                    }
                    if (inner.list_gen_mask(params) & self.env_mask) != 0 {
                        let len = inner.list_len(params);
                        for i in 0..len {
                            let child = inner.list_get(params, i).unwrap();
                            if (inner.node_gen_mask(child) & self.env_mask) != 0
                                && visited.insert(child)
                            {
                                stack.push(child);
                            }
                        }
                    }
                }
                IdNode::Record(row) => {
                    if (inner.node_gen_mask(row) & self.env_mask) != 0 && visited.insert(row) {
                        stack.push(row);
                    }
                }
                IdNode::RecordRow { fields, tail } => {
                    if (inner.node_gen_mask(tail) & self.env_mask) != 0 && visited.insert(tail) {
                        stack.push(tail);
                    }
                    let flen = inner.field_list_len(fields);
                    for i in 0..flen {
                        let (_, flist) = inner.field_list_get(fields, i).unwrap();
                        if (inner.list_gen_mask(flist) & self.env_mask) != 0 {
                            let alen = inner.list_len(flist);
                            for j in 0..alen {
                                let child = inner.list_get(flist, j).unwrap();
                                if (inner.node_gen_mask(child) & self.env_mask) != 0
                                    && visited.insert(child)
                                {
                                    stack.push(child);
                                }
                            }
                        }
                    }
                }
            }
        }
        false
    }

    fn has_matching_gen_list_iter(&self, inner: &IdTableInner, list: IdList) -> bool {
        if (inner.list_gen_mask(list) & self.env_mask) == 0 {
            return false;
        }
        let mut visited = HashSet::new();
        let len = inner.list_len(list);
        for i in 0..len {
            if self.has_matching_gen_with_visited(
                inner,
                inner.list_get(list, i).unwrap(),
                &mut visited,
            ) {
                return true;
            }
        }
        false
    }

    fn subst_iter(
        &mut self,
        inner: &mut IdTableInner,
        root: IdTy,
        root_mode: Mode,
    ) -> Result<(IdTy, bool), IdError> {
        enum Frame {
            Enter(IdTy, Mode),
            BuildCon {
                orig: IdTy,
                con: TyCon,
                count: usize,
                mode: Mode,
            },
            BuildTuple {
                orig: IdTy,
                count: usize,
                mode: Mode,
            },
            BuildFnNorm {
                orig: IdTy,
                param_count: usize,
                eff_replaced: bool,
            },
            BuildFnRaw {
                orig: IdTy,
                param_count: usize,
                has_row: bool,
            },
            BuildRecord {
                orig: IdTy,
                mode: Mode,
            },
            BuildRowNorm {
                orig: IdTy,
                orig_normal: bool,
                labels: Vec<FieldSym>,
                arg_counts: Vec<usize>,
                dropped_replaced: bool,
            },
            BuildRowRaw {
                orig: IdTy,
                labels: Vec<FieldSym>,
                arg_counts: Vec<usize>,
            },
        }

        let mut stack = vec![Frame::Enter(root, root_mode)];
        let mut vals: Vec<(IdTy, bool)> = Vec::new();

        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(id, mode) => {
                    if (inner.node_gen_mask(id) & self.env_mask) == 0 {
                        if mode == Mode::Raw || !inner.node_non_normal(id) {
                            vals.push((id, false));
                            continue;
                        }
                        if let Some(&res) = self.norm_memo.get(&id) {
                            vals.push(res);
                            continue;
                        }
                        let norm = inner.normalize_id_iter(id)?;
                        self.norm_memo.insert(id, (norm, false));
                        vals.push((norm, false));
                        continue;
                    }

                    let cached = match mode {
                        Mode::Norm => self.norm_memo.get(&id).copied(),
                        Mode::Raw => self.raw_memo.get(&id).copied(),
                    };
                    if let Some(res) = cached {
                        vals.push(res);
                        continue;
                    }

                    match inner.node(id) {
                        IdNode::Gen(i) => {
                            if let Some(&repl) = self.env.get(&i) {
                                let out = if mode == Mode::Norm && inner.node_non_normal(repl) {
                                    inner.normalize_id_iter(repl)?
                                } else {
                                    repl
                                };
                                vals.push((out, true));
                            } else {
                                vals.push((id, false));
                            }
                        }
                        IdNode::Var(_)
                        | IdNode::Rigid(_)
                        | IdNode::RowEmpty
                        | IdNode::Error => vals.push((id, false)),
                        IdNode::Con(con, args) => {
                            let len = inner.list_len(args);
                            stack.push(Frame::BuildCon { orig: id, con, count: len, mode });
                            for i in (0..len).rev() {
                                stack.push(Frame::Enter(inner.list_get(args, i).unwrap(), mode));
                            }
                        }
                        IdNode::Tuple(elems) => {
                            let len = inner.list_len(elems);
                            if len == 0 && mode == Mode::Norm {
                                let u = inner.intern_unit()?;
                                self.norm_memo.insert(id, (u, false));
                                vals.push((u, false));
                            } else {
                                stack.push(Frame::BuildTuple { orig: id, count: len, mode });
                                for i in (0..len).rev() {
                                    stack.push(Frame::Enter(
                                        inner.list_get(elems, i).unwrap(),
                                        mode,
                                    ));
                                }
                            }
                        }
                        IdNode::Fn(params, ret) => {
                            let len = inner.list_len(params);
                            match mode {
                                Mode::Norm => {
                                    stack.push(Frame::BuildFnNorm {
                                        orig: id,
                                        param_count: len,
                                        eff_replaced: false,
                                    });
                                    stack.push(Frame::Enter(ret, Mode::Norm));
                                    for i in (0..len).rev() {
                                        stack.push(Frame::Enter(
                                            inner.list_get(params, i).unwrap(),
                                            Mode::Norm,
                                        ));
                                    }
                                }
                                Mode::Raw => {
                                    stack.push(Frame::BuildFnRaw {
                                        orig: id,
                                        param_count: len,
                                        has_row: false,
                                    });
                                    stack.push(Frame::Enter(ret, Mode::Raw));
                                    for i in (0..len).rev() {
                                        stack.push(Frame::Enter(
                                            inner.list_get(params, i).unwrap(),
                                            Mode::Raw,
                                        ));
                                    }
                                }
                            }
                        }
                        IdNode::FnWithRow(params, ret, eff) => {
                            let len = inner.list_len(params);
                            match mode {
                                Mode::Norm => {
                                    let eff_replaced = self.has_matching_gen_iter(inner, eff);
                                    stack.push(Frame::BuildFnNorm {
                                        orig: id,
                                        param_count: len,
                                        eff_replaced,
                                    });
                                    stack.push(Frame::Enter(ret, Mode::Norm));
                                    for i in (0..len).rev() {
                                        stack.push(Frame::Enter(
                                            inner.list_get(params, i).unwrap(),
                                            Mode::Norm,
                                        ));
                                    }
                                }
                                Mode::Raw => {
                                    stack.push(Frame::BuildFnRaw {
                                        orig: id,
                                        param_count: len,
                                        has_row: true,
                                    });
                                    stack.push(Frame::Enter(eff, Mode::Raw));
                                    stack.push(Frame::Enter(ret, Mode::Raw));
                                    for i in (0..len).rev() {
                                        stack.push(Frame::Enter(
                                            inner.list_get(params, i).unwrap(),
                                            Mode::Raw,
                                        ));
                                    }
                                }
                            }
                        }
                        IdNode::Record(row) => {
                            stack.push(Frame::BuildRecord { orig: id, mode });
                            stack.push(Frame::Enter(row, mode));
                        }
                        IdNode::RecordRow { fields, tail } => {
                            let flen = inner.field_list_len(fields);
                            match mode {
                                Mode::Norm => {
                                    let orig_normal = !inner.node_non_normal(id);
                                    let mut kept: Vec<(FieldSym, IdList)> =
                                        Vec::with_capacity(flen);
                                    let mut dropped_replaced = false;
                                    for i in 0..flen {
                                        let (sym, flist) = inner.field_list_get(fields, i).unwrap();
                                        if orig_normal
                                            || inner.field_name_str(sym).starts_with(FIELD_PREFIX)
                                        {
                                            kept.push((sym, flist));
                                        } else if !dropped_replaced {
                                            dropped_replaced =
                                                self.has_matching_gen_list_iter(inner, flist);
                                        }
                                    }
                                    let labels: Vec<FieldSym> =
                                        kept.iter().map(|&(s, _)| s).collect();
                                    let arg_counts: Vec<usize> =
                                        kept.iter().map(|&(_, l)| inner.list_len(l)).collect();
                                    stack.push(Frame::BuildRowNorm {
                                        orig: id,
                                        orig_normal,
                                        labels,
                                        arg_counts,
                                        dropped_replaced,
                                    });
                                    stack.push(Frame::Enter(tail, Mode::Raw));
                                    for &(_, flist) in kept.iter().rev() {
                                        let alen = inner.list_len(flist);
                                        for j in (0..alen).rev() {
                                            stack.push(Frame::Enter(
                                                inner.list_get(flist, j).unwrap(),
                                                Mode::Norm,
                                            ));
                                        }
                                    }
                                }
                                Mode::Raw => {
                                    let mut labels = Vec::with_capacity(flen);
                                    let mut arg_counts = Vec::with_capacity(flen);
                                    let mut all = Vec::with_capacity(flen);
                                    for i in 0..flen {
                                        let (sym, flist) = inner.field_list_get(fields, i).unwrap();
                                        labels.push(sym);
                                        arg_counts.push(inner.list_len(flist));
                                        all.push(flist);
                                    }
                                    stack.push(Frame::BuildRowRaw { orig: id, labels, arg_counts });
                                    stack.push(Frame::Enter(tail, Mode::Raw));
                                    for flist in all.into_iter().rev() {
                                        let alen = inner.list_len(flist);
                                        for j in (0..alen).rev() {
                                            stack.push(Frame::Enter(
                                                inner.list_get(flist, j).unwrap(),
                                                Mode::Raw,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Frame::BuildCon { orig, con, count, mode } => {
                    let start = vals.len() - count;
                    self.scratch.clear();
                    let mut rep = false;
                    for &(cid, crep) in &vals[start..] {
                        self.scratch.push(cid);
                        rep |= crep;
                    }
                    vals.truncate(start);
                    let out = if !rep && (mode == Mode::Raw || !inner.node_non_normal(orig)) {
                        orig
                    } else {
                        let list = inner.intern_list(&self.scratch)?;
                        inner.intern_node(IdNode::Con(con, list))?
                    };
                    let res = (out, rep);
                    match mode {
                        Mode::Norm => {
                            self.norm_memo.insert(orig, res);
                        }
                        Mode::Raw => {
                            self.raw_memo.insert(orig, res);
                        }
                    }
                    vals.push(res);
                }
                Frame::BuildTuple { orig, count, mode } => {
                    let start = vals.len() - count;
                    self.scratch.clear();
                    let mut rep = false;
                    for &(cid, crep) in &vals[start..] {
                        self.scratch.push(cid);
                        rep |= crep;
                    }
                    vals.truncate(start);
                    let out = if !rep && (mode == Mode::Raw || !inner.node_non_normal(orig)) {
                        orig
                    } else {
                        let list = inner.intern_list(&self.scratch)?;
                        inner.intern_node(IdNode::Tuple(list))?
                    };
                    let res = (out, rep);
                    match mode {
                        Mode::Norm => {
                            self.norm_memo.insert(orig, res);
                        }
                        Mode::Raw => {
                            self.raw_memo.insert(orig, res);
                        }
                    }
                    vals.push(res);
                }
                Frame::BuildFnNorm { orig, param_count, eff_replaced } => {
                    let (ret_id, ret_rep) = vals.pop().unwrap();
                    let start = vals.len() - param_count;
                    self.scratch.clear();
                    let mut rep = eff_replaced || ret_rep;
                    for &(pid, prep) in &vals[start..] {
                        self.scratch.push(pid);
                        rep |= prep;
                    }
                    vals.truncate(start);
                    let out = if !rep && !inner.node_non_normal(orig) {
                        orig
                    } else {
                        let params = inner.intern_list(&self.scratch)?;
                        inner.intern_node(IdNode::Fn(params, ret_id))?
                    };
                    let res = (out, rep);
                    self.norm_memo.insert(orig, res);
                    vals.push(res);
                }
                Frame::BuildFnRaw { orig, param_count, has_row } => {
                    let (eff_opt, eff_rep) = if has_row {
                        let (e, er) = vals.pop().unwrap();
                        (Some(e), er)
                    } else {
                        (None, false)
                    };
                    let (ret_id, ret_rep) = vals.pop().unwrap();
                    let start = vals.len() - param_count;
                    self.scratch.clear();
                    let mut rep = eff_rep || ret_rep;
                    for &(pid, prep) in &vals[start..] {
                        self.scratch.push(pid);
                        rep |= prep;
                    }
                    vals.truncate(start);
                    let out = if !rep {
                        orig
                    } else {
                        let params = inner.intern_list(&self.scratch)?;
                        let node = match eff_opt {
                            Some(e) if !matches!(inner.node(e), IdNode::RowEmpty) => {
                                IdNode::FnWithRow(params, ret_id, e)
                            }
                            _ => IdNode::Fn(params, ret_id),
                        };
                        inner.intern_node(node)?
                    };
                    let res = (out, rep);
                    self.raw_memo.insert(orig, res);
                    vals.push(res);
                }
                Frame::BuildRecord { orig, mode } => {
                    let (row_id, rep) = vals.pop().unwrap();
                    let out = if !rep && (mode == Mode::Raw || !inner.node_non_normal(orig)) {
                        orig
                    } else {
                        inner.intern_node(IdNode::Record(row_id))?
                    };
                    let res = (out, rep);
                    match mode {
                        Mode::Norm => {
                            self.norm_memo.insert(orig, res);
                        }
                        Mode::Raw => {
                            self.raw_memo.insert(orig, res);
                        }
                    }
                    vals.push(res);
                }
                Frame::BuildRowNorm {
                    orig,
                    orig_normal,
                    labels,
                    arg_counts,
                    dropped_replaced,
                } => {
                    let (tail_id, tail_rep) = vals.pop().unwrap();
                    let total: usize = arg_counts.iter().sum();
                    let start = vals.len() - total;
                    let mut rep = dropped_replaced || tail_rep;
                    for &(_, crep) in &vals[start..] {
                        rep |= crep;
                    }

                    if !rep && orig_normal {
                        vals.truncate(start);
                        let res = (orig, false);
                        self.norm_memo.insert(orig, res);
                        vals.push(res);
                        continue;
                    }

                    let mut fields: Vec<(FieldSym, IdList)> = Vec::with_capacity(labels.len());
                    let mut cursor = start;
                    for (sym, count) in labels.into_iter().zip(arg_counts) {
                        self.scratch.clear();
                        for &(aid, _) in &vals[cursor..cursor + count] {
                            self.scratch.push(aid);
                        }
                        cursor += count;
                        let flist = inner.intern_list(&self.scratch)?;
                        fields.push((sym, flist));
                    }
                    vals.truncate(start);

                    let mut expanded_tail = false;
                    let effective_tail = match inner.node(tail_id) {
                        IdNode::RecordRow { fields: tail_fields, tail: final_tail } => {
                            expanded_tail = true;
                            let tlen = inner.field_list_len(tail_fields);
                            for i in 0..tlen {
                                let (sym, flist) = inner.field_list_get(tail_fields, i).unwrap();
                                if inner.field_name_str(sym).starts_with(FIELD_PREFIX) {
                                    let norm_flist = if inner.list_non_normal(flist) {
                                        inner.normalize_list_iter(flist)?
                                    } else {
                                        flist
                                    };
                                    fields.push((sym, norm_flist));
                                }
                            }
                            final_tail
                        }
                        _ => tail_id,
                    };

                    let out = if fields.is_empty() {
                        effective_tail
                    } else {
                        if !orig_normal || expanded_tail {
                            fields.sort_by(|a, b| {
                                inner.field_name_str(a.0).cmp(inner.field_name_str(b.0))
                            });
                        }
                        let fl = inner.intern_field_list(&fields)?;
                        inner.intern_node(IdNode::RecordRow { fields: fl, tail: effective_tail })?
                    };
                    let res = (out, rep);
                    self.norm_memo.insert(orig, res);
                    vals.push(res);
                }
                Frame::BuildRowRaw { orig, labels, arg_counts } => {
                    let (tail_id, tail_rep) = vals.pop().unwrap();
                    let total: usize = arg_counts.iter().sum();
                    let start = vals.len() - total;
                    let mut rep = tail_rep;
                    for &(_, crep) in &vals[start..] {
                        rep |= crep;
                    }

                    if !rep {
                        vals.truncate(start);
                        let res = (orig, false);
                        self.raw_memo.insert(orig, res);
                        vals.push(res);
                        continue;
                    }

                    let mut fields: Vec<(FieldSym, IdList)> = Vec::with_capacity(labels.len());
                    let mut cursor = start;
                    for (sym, count) in labels.into_iter().zip(arg_counts) {
                        self.scratch.clear();
                        for &(aid, _) in &vals[cursor..cursor + count] {
                            self.scratch.push(aid);
                        }
                        cursor += count;
                        let flist = inner.intern_list(&self.scratch)?;
                        fields.push((sym, flist));
                    }
                    vals.truncate(start);

                    let effective_tail = match inner.node(tail_id) {
                        IdNode::RecordRow { fields: tail_fields, tail: final_tail } => {
                            let tlen = inner.field_list_len(tail_fields);
                            for i in 0..tlen {
                                fields.push(inner.field_list_get(tail_fields, i).unwrap());
                            }
                            final_tail
                        }
                        _ => tail_id,
                    };

                    let fl = inner.intern_field_list(&fields)?;
                    let out =
                        inner.intern_node(IdNode::RecordRow { fields: fl, tail: effective_tail })?;
                    let res = (out, rep);
                    self.raw_memo.insert(orig, res);
                    vals.push(res);
                }
            }
        }

        debug_assert_eq!(vals.len(), 1);
        Ok(vals.pop().unwrap())
    }
}

//! `std::arena`: `Arena<T>` with typed, generational `Id<T>` handles.
//!
//! The shape graphs, ECS worlds and compiler IRs take in a language without
//! mutable references: nodes live in one arena and point at each other by
//! `Id`. A removed slot is reused, but its generation is bumped first, so a
//! stale `Id` to the old occupant finds nothing instead of aliasing the new
//! one. The pure-Ker twin (`ker/arena.ker`) is a value with the same rules.

use std::fmt;
use std::marker::PhantomData;

/// A handle to a value in an [`Arena`] of `T`s.
pub struct Id<T> {
    index: u32,
    generation: u32,
    _t: PhantomData<fn() -> T>,
}

impl<T> Id<T> {
    pub fn index(&self) -> usize {
        self.index as usize
    }

    pub fn generation(&self) -> u32 {
        self.generation
    }
}

// Manual impls: `Id<T>` is a plain handle whatever `T` is.
impl<T> Clone for Id<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Id<T> {}

impl<T> PartialEq for Id<T> {
    fn eq(&self, o: &Self) -> bool {
        self.index == o.index && self.generation == o.generation
    }
}

impl<T> Eq for Id<T> {}

impl<T> PartialOrd for Id<T> {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl<T> Ord for Id<T> {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        (self.index, self.generation).cmp(&(o.index, o.generation))
    }
}

impl<T> std::hash::Hash for Id<T> {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        (self.index, self.generation).hash(h)
    }
}

impl<T> fmt::Debug for Id<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Id({}v{})", self.index, self.generation)
    }
}

#[derive(Clone, Debug)]
enum Slot<T> {
    Occupied { generation: u32, value: T },
    Vacant { generation: u32 },
}

/// A generational arena.
#[derive(Clone, Debug)]
pub struct Arena<T> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
    len: usize,
}

impl<T> Default for Arena<T> {
    fn default() -> Self {
        Arena { slots: Vec::new(), free: Vec::new(), len: 0 }
    }
}

impl<T> Arena<T> {
    pub fn new() -> Arena<T> {
        Arena::default()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Store `value`, reusing a freed slot when there is one.
    pub fn insert(&mut self, value: T) -> Id<T> {
        self.len += 1;
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            let generation = match slot {
                Slot::Vacant { generation } => *generation,
                Slot::Occupied { .. } => unreachable!("free list names an occupied slot"),
            };
            *slot = Slot::Occupied { generation, value };
            return Id { index, generation, _t: PhantomData };
        }
        let index = u32::try_from(self.slots.len()).expect("arena holds at most u32::MAX slots");
        self.slots.push(Slot::Occupied { generation: 0, value });
        Id { index, generation: 0, _t: PhantomData }
    }

    pub fn get(&self, id: Id<T>) -> Option<&T> {
        match self.slots.get(id.index as usize) {
            Some(Slot::Occupied { generation, value }) if *generation == id.generation => Some(value),
            _ => None,
        }
    }

    pub fn get_mut(&mut self, id: Id<T>) -> Option<&mut T> {
        match self.slots.get_mut(id.index as usize) {
            Some(Slot::Occupied { generation, value }) if *generation == id.generation => Some(value),
            _ => None,
        }
    }

    pub fn contains(&self, id: Id<T>) -> bool {
        self.get(id).is_some()
    }

    /// Replace the value behind a live `id`, returning the old one.
    pub fn set(&mut self, id: Id<T>, value: T) -> Option<T> {
        self.get_mut(id).map(|v| std::mem::replace(v, value))
    }

    /// Remove the value behind `id`; every copy of `id` goes stale.
    pub fn remove(&mut self, id: Id<T>) -> Option<T> {
        let slot = self.slots.get_mut(id.index as usize)?;
        match slot {
            Slot::Occupied { generation, .. } if *generation == id.generation => {
                // A slot whose generation would wrap is retired, never reused.
                let next = generation.checked_add(1);
                let old = std::mem::replace(slot, Slot::Vacant { generation: next.unwrap_or(u32::MAX) });
                self.len -= 1;
                if next.is_some() {
                    self.free.push(id.index);
                }
                match old {
                    Slot::Occupied { value, .. } => Some(value),
                    Slot::Vacant { .. } => None,
                }
            }
            _ => None,
        }
    }

    /// Live entries in slot order.
    pub fn iter(&self) -> impl Iterator<Item = (Id<T>, &T)> {
        self.slots.iter().enumerate().filter_map(|(i, s)| match s {
            Slot::Occupied { generation, value } => Some((Id { index: i as u32, generation: *generation, _t: PhantomData }, value)),
            Slot::Vacant { .. } => None,
        })
    }

    pub fn ids(&self) -> Vec<Id<T>> {
        self.iter().map(|(id, _)| id).collect()
    }
}

impl<T> std::ops::Index<Id<T>> for Arena<T> {
    type Output = T;
    fn index(&self, id: Id<T>) -> &T {
        self.get(id).expect("stale or foreign arena Id")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_ids_never_alias_a_reused_slot() {
        let mut a: Arena<&str> = Arena::new();
        let x = a.insert("x");
        let y = a.insert("y");
        assert_eq!((a.len(), a[x], a[y]), (2, "x", "y"));
        assert_eq!(a.remove(x), Some("x"));
        assert_eq!(a.remove(x), None, "double remove");
        let z = a.insert("z");
        assert_eq!(z.index(), x.index(), "slot reused");
        assert_ne!(z, x);
        assert_eq!(a.get(x), None, "stale handle finds nothing");
        assert_eq!(a.get(z), Some(&"z"));
        assert_eq!(a.set(y, "Y"), Some("y"));
        assert_eq!(a.set(x, "nope"), None);
        let live: Vec<&str> = a.iter().map(|(_, v)| *v).collect();
        assert_eq!(live, vec!["z", "Y"]);
    }

    #[test]
    fn cyclic_graph_by_ids() {
        struct Node {
            name: &'static str,
            next: Option<Id<Node>>,
        }
        let mut g: Arena<Node> = Arena::new();
        let a = g.insert(Node { name: "a", next: None });
        let b = g.insert(Node { name: "b", next: Some(a) });
        g.get_mut(a).unwrap().next = Some(b);
        let mut cur = a;
        let mut seen = Vec::new();
        for _ in 0..4 {
            seen.push(g[cur].name);
            cur = g[cur].next.unwrap();
        }
        assert_eq!(seen, vec!["a", "b", "a", "b"]);
    }
}

//! Typed ids for resolved entities. They live outside `resolve` so that
//! `types` can name them without importing the resolver.

use crate::ast::NodeId;

macro_rules! id_type {
    ($($name:ident),*) => {$(
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub u32);
        impl $name {
            pub fn index(self) -> usize { self.0 as usize }
        }
    )*};
}

id_type!(DefId, TypeId, CtorId, EffectId, OpId, TraitId, ImplId, AliasId, BuiltinId, RowAliasId);

/// A local binder (parameter, `let`/pattern variable, local `fn`, handler
/// state, `resume`, `result`), identified by its binding node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LocalId(pub NodeId);

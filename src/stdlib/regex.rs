//! `std::regex`: a Thompson-NFA regex engine run as a PikeVM.
//!
//! Every search is `O(len(text) * len(program))` time and
//! `O(len(program) * groups)` memory, whatever the pattern: there is no
//! backtracking, so `(a+)+b` against 50,000 `a`s is a linear scan rather
//! than an exponential one. Matching is leftmost-first (Perl/RE2
//! priority: the earliest start wins, then the preferred alternative and
//! the greedy or lazy choice of each quantifier).
//!
//! Syntax: literals; `.` (any char but `\n`); classes `[a-z]`, `[^...]`;
//! escapes `\d \D \w \W \s \S \n \t \r` and `\` before any punctuation;
//! anchors `^ $` (text start and end) and `\b \B`; groups `(...)`,
//! non-capturing `(?:...)`; alternation `|`; quantifiers `* + ? {m}
//! {m,} {m,n}`, each optionally lazy (`?` suffix). Positions are UTF-8
//! byte offsets into the searched text, always on char boundaries.

use std::fmt;

/// Most instructions a compiled program may have (counted repetition
/// copies its operand, so `(a{1000}){1000}` is refused, not expanded).
pub const MAX_PROGRAM: usize = 100_000;
/// Largest bound in `{m,n}`.
pub const MAX_REPEAT: u32 = 1_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegexError {
    /// Char offset in the pattern.
    pub offset: usize,
    pub message: String,
}

impl fmt::Display for RegexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "regex error at {}: {}", self.offset, self.message)
    }
}

impl std::error::Error for RegexError {}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ClassItem {
    Range(char, char),
    Digit(bool),
    Word(bool),
    Space(bool),
}

fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

impl ClassItem {
    fn matches(&self, c: char) -> bool {
        match *self {
            ClassItem::Range(lo, hi) => lo <= c && c <= hi,
            ClassItem::Digit(neg) => c.is_ascii_digit() != neg,
            ClassItem::Word(neg) => is_word(c) != neg,
            ClassItem::Space(neg) => c.is_ascii_whitespace() != neg,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Pred {
    Any,
    Lit(char),
    Class { negated: bool, items: Vec<ClassItem> },
}

impl Pred {
    fn matches(&self, c: char) -> bool {
        match self {
            Pred::Any => c != '\n',
            Pred::Lit(k) => *k == c,
            Pred::Class { negated, items } => items.iter().any(|i| i.matches(c)) != *negated,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Look {
    Start,
    End,
    WordBoundary,
    NotWordBoundary,
}

#[derive(Clone, Debug)]
enum Ast {
    Empty,
    Pred(Pred),
    Look(Look),
    Concat(Vec<Ast>),
    Alt(Vec<Ast>),
    Repeat { node: Box<Ast>, min: u32, max: Option<u32>, greedy: bool },
    Group(usize, Box<Ast>),
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
    groups: usize,
    depth: usize,
}

impl Parser {
    fn err<T>(&self, message: impl Into<String>) -> Result<T, RegexError> {
        Err(RegexError { offset: self.pos, message: message.into() })
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn parse_alt(&mut self) -> Result<Ast, RegexError> {
        self.depth += 1;
        if self.depth > 200 {
            return self.err("pattern nests too deeply");
        }
        let mut branches = vec![self.parse_concat()?];
        while self.peek() == Some('|') {
            self.bump();
            branches.push(self.parse_concat()?);
        }
        self.depth -= 1;
        Ok(if branches.len() == 1 { branches.pop().expect("one branch") } else { Ast::Alt(branches) })
    }

    fn parse_concat(&mut self) -> Result<Ast, RegexError> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            items.push(self.parse_repeat()?);
        }
        Ok(match items.len() {
            0 => Ast::Empty,
            1 => items.pop().expect("one item"),
            _ => Ast::Concat(items),
        })
    }

    fn parse_repeat(&mut self) -> Result<Ast, RegexError> {
        let mut node = self.parse_atom()?;
        let mut quantified = false;
        loop {
            let at = self.pos;
            let (min, max) = match self.peek() {
                Some('*') => {
                    self.bump();
                    (0, None)
                }
                Some('+') => {
                    self.bump();
                    (1, None)
                }
                Some('?') => {
                    self.bump();
                    (0, Some(1))
                }
                Some('{') => match self.counted()? {
                    Some(b) => b,
                    None => break,
                },
                _ => break,
            };
            if matches!(node, Ast::Look(_) | Ast::Empty) {
                return Err(RegexError { offset: at, message: "nothing to repeat".into() });
            }
            if quantified {
                return Err(RegexError { offset: at, message: "a quantifier cannot follow another (group it: `(a*)*`)".into() });
            }
            quantified = true;
            let greedy = if self.peek() == Some('?') {
                self.bump();
                false
            } else {
                true
            };
            node = Ast::Repeat { node: Box::new(node), min, max, greedy };
        }
        Ok(node)
    }

    /// `{m}`, `{m,}` or `{m,n}`; `None` (nothing consumed) when the brace
    /// does not start a counted repetition, so it is a literal `{`.
    fn counted(&mut self) -> Result<Option<(u32, Option<u32>)>, RegexError> {
        let save = self.pos;
        self.bump();
        let number = |p: &mut Parser| -> Option<u32> {
            let start = p.pos;
            while p.peek().is_some_and(|c| c.is_ascii_digit()) {
                p.bump();
            }
            if p.pos == start || p.pos - start > 6 {
                return None;
            }
            p.chars[start..p.pos].iter().collect::<String>().parse().ok()
        };
        let Some(lo) = number(self) else {
            self.pos = save;
            return Ok(None);
        };
        let hi = if self.peek() == Some(',') {
            self.bump();
            if self.peek() == Some('}') {
                None
            } else {
                match number(self) {
                    Some(h) => Some(h),
                    None => {
                        self.pos = save;
                        return Ok(None);
                    }
                }
            }
        } else {
            Some(lo)
        };
        if self.bump() != Some('}') {
            self.pos = save;
            return Ok(None);
        }
        if hi.is_some_and(|h| h < lo) {
            return Err(RegexError { offset: save, message: "repetition bounds out of order".into() });
        }
        if lo > MAX_REPEAT || hi.is_some_and(|h| h > MAX_REPEAT) {
            return Err(RegexError { offset: save, message: format!("repetition bound exceeds {MAX_REPEAT}") });
        }
        Ok(Some((lo, hi)))
    }

    fn parse_atom(&mut self) -> Result<Ast, RegexError> {
        let at = self.pos;
        let Some(c) = self.bump() else { return self.err("unexpected end of pattern") };
        match c {
            '.' => Ok(Ast::Pred(Pred::Any)),
            '^' => Ok(Ast::Look(Look::Start)),
            '$' => Ok(Ast::Look(Look::End)),
            '(' => {
                let capture = if self.peek() == Some('?') {
                    if self.chars.get(self.pos + 1) != Some(&':') {
                        return self.err("only `(?:...)` groups are supported");
                    }
                    self.pos += 2;
                    None
                } else {
                    self.groups += 1;
                    Some(self.groups)
                };
                let inner = self.parse_alt()?;
                if self.bump() != Some(')') {
                    return Err(RegexError { offset: at, message: "unclosed `(`".into() });
                }
                Ok(match capture {
                    Some(g) => Ast::Group(g, Box::new(inner)),
                    None => inner,
                })
            }
            ')' => Err(RegexError { offset: at, message: "unmatched `)`".into() }),
            '[' => self.parse_class(at),
            '\\' => self.parse_escape(),
            '*' | '+' | '?' => Err(RegexError { offset: at, message: format!("nothing to repeat before `{c}`") }),
            other => Ok(Ast::Pred(Pred::Lit(other))),
        }
    }

    fn escape_item(&mut self, in_class: bool) -> Result<Result<ClassItem, Look>, RegexError> {
        let Some(c) = self.bump() else { return self.err("trailing backslash") };
        Ok(Ok(match c {
            'd' => ClassItem::Digit(false),
            'D' => ClassItem::Digit(true),
            'w' => ClassItem::Word(false),
            'W' => ClassItem::Word(true),
            's' => ClassItem::Space(false),
            'S' => ClassItem::Space(true),
            'n' => ClassItem::Range('\n', '\n'),
            't' => ClassItem::Range('\t', '\t'),
            'r' => ClassItem::Range('\r', '\r'),
            'b' if !in_class => return Ok(Err(Look::WordBoundary)),
            'B' if !in_class => return Ok(Err(Look::NotWordBoundary)),
            c if c.is_ascii_punctuation() || c == ' ' => ClassItem::Range(c, c),
            c => return self.err(format!("unknown escape `\\{c}`")),
        }))
    }

    fn parse_escape(&mut self) -> Result<Ast, RegexError> {
        Ok(match self.escape_item(false)? {
            Err(look) => Ast::Look(look),
            Ok(ClassItem::Range(a, b)) if a == b => Ast::Pred(Pred::Lit(a)),
            Ok(item) => Ast::Pred(Pred::Class { negated: false, items: vec![item] }),
        })
    }

    fn parse_class(&mut self, at: usize) -> Result<Ast, RegexError> {
        let negated = self.peek() == Some('^');
        if negated {
            self.bump();
        }
        let mut items = Vec::new();
        let mut first = true;
        loop {
            let Some(c) = self.bump() else { return Err(RegexError { offset: at, message: "unclosed `[`".into() }) };
            if c == ']' && !first {
                return Ok(Ast::Pred(Pred::Class { negated, items }));
            }
            first = false;
            let lo = if c == '\\' {
                match self.escape_item(true)? {
                    Ok(ClassItem::Range(a, b)) if a == b => a,
                    Ok(item) => {
                        items.push(item);
                        continue;
                    }
                    Err(_) => unreachable!("no assertions inside a class"),
                }
            } else {
                c
            };
            if self.peek() == Some('-') && self.chars.get(self.pos + 1).is_some_and(|&x| x != ']') {
                self.bump();
                let hi = match self.bump() {
                    Some('\\') => match self.escape_item(true)? {
                        Ok(ClassItem::Range(a, b)) if a == b => a,
                        _ => return self.err("a class range ends in a single character"),
                    },
                    Some(h) => h,
                    None => return Err(RegexError { offset: at, message: "unclosed `[`".into() }),
                };
                if hi < lo {
                    return self.err("character range out of order");
                }
                items.push(ClassItem::Range(lo, hi));
            } else {
                items.push(ClassItem::Range(lo, lo));
            }
        }
    }
}

#[derive(Clone, Debug)]
enum Inst {
    Char(Pred),
    Split(usize, usize),
    Jmp(usize),
    Save(usize),
    Look(Look),
    Match,
}

struct Compiler {
    prog: Vec<Inst>,
}

impl Compiler {
    fn push(&mut self, i: Inst) -> Result<usize, RegexError> {
        if self.prog.len() >= MAX_PROGRAM {
            return Err(RegexError { offset: 0, message: format!("pattern compiles to more than {MAX_PROGRAM} instructions") });
        }
        self.prog.push(i);
        Ok(self.prog.len() - 1)
    }

    fn emit(&mut self, ast: &Ast) -> Result<(), RegexError> {
        match ast {
            Ast::Empty => {}
            Ast::Pred(p) => {
                self.push(Inst::Char(p.clone()))?;
            }
            Ast::Look(l) => {
                self.push(Inst::Look(*l))?;
            }
            Ast::Concat(xs) => {
                for x in xs {
                    self.emit(x)?;
                }
            }
            Ast::Alt(bs) => {
                // split L1, next; L1: b0; jmp end; next: split L2, ...
                let mut jumps = Vec::new();
                for (i, b) in bs.iter().enumerate() {
                    if i + 1 < bs.len() {
                        let split = self.push(Inst::Split(0, 0))?;
                        self.emit(b)?;
                        jumps.push(self.push(Inst::Jmp(0))?);
                        let next = self.prog.len();
                        self.prog[split] = Inst::Split(split + 1, next);
                    } else {
                        self.emit(b)?;
                    }
                }
                let end = self.prog.len();
                for j in jumps {
                    self.prog[j] = Inst::Jmp(end);
                }
            }
            Ast::Group(g, inner) => {
                self.push(Inst::Save(2 * g))?;
                self.emit(inner)?;
                self.push(Inst::Save(2 * g + 1))?;
            }
            Ast::Repeat { node, min, max, greedy } => {
                for _ in 0..*min {
                    self.emit(node)?;
                }
                let order = |body: usize, out: usize| if *greedy { Inst::Split(body, out) } else { Inst::Split(out, body) };
                match max {
                    None => {
                        let split = self.push(Inst::Split(0, 0))?;
                        self.emit(node)?;
                        self.push(Inst::Jmp(split))?;
                        let end = self.prog.len();
                        self.prog[split] = order(split + 1, end);
                    }
                    Some(m) => {
                        let mut splits = Vec::new();
                        for _ in *min..*m {
                            splits.push(self.push(Inst::Split(0, 0))?);
                            self.emit(node)?;
                        }
                        let end = self.prog.len();
                        for s in splits {
                            self.prog[s] = order(s + 1, end);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// A compiled regular expression.
#[derive(Clone, Debug)]
pub struct Regex {
    pattern: String,
    prog: Vec<Inst>,
    /// Capture groups, not counting group 0 (the whole match).
    groups: usize,
}

/// The byte spans of a match's groups (`0` is the whole match).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Captures {
    spans: Vec<Option<(usize, usize)>>,
}

impl Captures {
    pub fn get(&self, i: usize) -> Option<(usize, usize)> {
        self.spans.get(i).copied().flatten()
    }

    /// The text of group `i` in `text` (the string that was searched).
    pub fn text<'t>(&self, text: &'t str, i: usize) -> Option<&'t str> {
        self.get(i).map(|(a, b)| &text[a..b])
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }
}

const NONE: usize = usize::MAX;

/// Sparse set of instruction indices in insertion (priority) order, each
/// with its own copy of the capture slots.
struct Threads {
    dense: Vec<usize>,
    sparse: Vec<usize>,
    slots: Vec<usize>,
    nslots: usize,
}

impl Threads {
    fn new(n: usize, nslots: usize) -> Threads {
        Threads { dense: Vec::with_capacity(n), sparse: vec![0; n], slots: vec![NONE; n * nslots], nslots }
    }

    fn contains(&self, pc: usize) -> bool {
        let i = self.sparse[pc];
        i < self.dense.len() && self.dense[i] == pc
    }

    fn insert(&mut self, pc: usize) {
        self.sparse[pc] = self.dense.len();
        self.dense.push(pc);
    }

    fn clear(&mut self) {
        self.dense.clear();
    }

    fn slots_of(&self, pc: usize) -> &[usize] {
        &self.slots[pc * self.nslots..(pc + 1) * self.nslots]
    }
}

enum Frame {
    Explore(usize),
    Restore(usize, usize),
}

struct Search<'r, 't> {
    prog: &'r [Inst],
    text: &'t str,
    stack: Vec<Frame>,
}

impl Search<'_, '_> {
    fn look(&self, l: Look, pos: usize) -> bool {
        let before = self.text[..pos].chars().next_back();
        let after = self.text[pos..].chars().next();
        match l {
            Look::Start => pos == 0,
            Look::End => pos == self.text.len(),
            Look::WordBoundary | Look::NotWordBoundary => {
                let edge = before.is_some_and(is_word) != after.is_some_and(is_word);
                edge == (l == Look::WordBoundary)
            }
        }
    }

    /// Add `pc` and everything reachable from it without consuming input
    /// to `list` at text offset `pos`, in priority order. `slots` is the
    /// thread's capture state; `Save`s are undone on the way back out.
    fn add(&mut self, list: &mut Threads, pc: usize, pos: usize, slots: &mut [usize]) {
        self.stack.push(Frame::Explore(pc));
        while let Some(f) = self.stack.pop() {
            match f {
                Frame::Restore(s, v) => slots[s] = v,
                Frame::Explore(mut pc) => loop {
                    if list.contains(pc) {
                        break;
                    }
                    list.insert(pc);
                    match &self.prog[pc] {
                        Inst::Jmp(t) => pc = *t,
                        Inst::Split(a, b) => {
                            self.stack.push(Frame::Explore(*b));
                            pc = *a;
                        }
                        Inst::Save(s) => {
                            if *s < slots.len() {
                                self.stack.push(Frame::Restore(*s, slots[*s]));
                                slots[*s] = pos;
                            }
                            pc += 1;
                        }
                        Inst::Look(l) => {
                            if !self.look(*l, pos) {
                                break;
                            }
                            pc += 1;
                        }
                        Inst::Char(_) | Inst::Match => {
                            let n = list.nslots;
                            list.slots[pc * n..(pc + 1) * n].copy_from_slice(slots);
                            break;
                        }
                    }
                },
            }
        }
    }
}

impl Regex {
    pub fn new(pattern: &str) -> Result<Regex, RegexError> {
        let mut p = Parser { chars: pattern.chars().collect(), pos: 0, groups: 0, depth: 0 };
        let ast = p.parse_alt()?;
        if p.pos != p.chars.len() {
            return p.err(format!("unexpected `{}`", p.chars[p.pos]));
        }
        let mut c = Compiler { prog: Vec::new() };
        c.push(Inst::Save(0))?;
        c.emit(&ast)?;
        c.push(Inst::Save(1))?;
        c.push(Inst::Match)?;
        Ok(Regex { pattern: pattern.to_string(), prog: c.prog, groups: p.groups })
    }

    /// [`Regex::new`].
    pub fn compile(pattern: &str) -> Result<Regex, RegexError> {
        Regex::new(pattern)
    }

    pub fn as_str(&self) -> &str {
        &self.pattern
    }

    /// Capture groups in the pattern (group 0 not counted).
    pub fn group_count(&self) -> usize {
        self.groups
    }

    /// Instructions in the compiled program (the `M` of `O(N * M)`).
    pub fn program_len(&self) -> usize {
        self.prog.len()
    }

    /// The PikeVM: the leftmost-first match starting at or after `start`,
    /// with `nslots` capture slots (2 for just the span, 0 for a yes/no).
    fn run(&self, text: &str, start: usize, nslots: usize) -> Option<Vec<usize>> {
        if start > text.len() || !text.is_char_boundary(start) {
            return None;
        }
        let n = self.prog.len();
        let mut clist = Threads::new(n, nslots);
        let mut nlist = Threads::new(n, nslots);
        let mut s = Search { prog: &self.prog, text, stack: Vec::new() };
        let mut scratch = vec![NONE; nslots];
        let mut matched: Option<Vec<usize>> = None;
        let mut pos = start;
        loop {
            if matched.is_none() {
                scratch.fill(NONE);
                s.add(&mut clist, 0, pos, &mut scratch);
            }
            if clist.dense.is_empty() {
                break;
            }
            let ch = text[pos..].chars().next();
            let next = pos + ch.map_or(0, char::len_utf8);
            for i in 0..clist.dense.len() {
                let pc = clist.dense[i];
                match &self.prog[pc] {
                    Inst::Match => {
                        matched = Some(clist.slots_of(pc).to_vec());
                        if nslots == 0 {
                            return matched;
                        }
                        // Lower-priority threads can only produce a
                        // less-preferred match.
                        break;
                    }
                    Inst::Char(p) => {
                        if let Some(c) = ch {
                            if p.matches(c) {
                                scratch.copy_from_slice(clist.slots_of(pc));
                                s.add(&mut nlist, pc + 1, next, &mut scratch);
                            }
                        }
                    }
                    _ => {}
                }
            }
            if ch.is_none() {
                break;
            }
            std::mem::swap(&mut clist, &mut nlist);
            nlist.clear();
            pos = next;
        }
        matched
    }

    pub fn is_match(&self, text: &str) -> bool {
        self.run(text, 0, 0).is_some()
    }

    /// The byte span of the leftmost-first match.
    pub fn find(&self, text: &str) -> Option<(usize, usize)> {
        self.find_at(text, 0)
    }

    /// [`Regex::find`] starting at byte offset `start` (`^`, `$` and `\b`
    /// still see the whole text).
    pub fn find_at(&self, text: &str, start: usize) -> Option<(usize, usize)> {
        self.run(text, start, 2).map(|s| (s[0], s[1]))
    }

    /// Every non-overlapping match, left to right. After an empty match the
    /// search resumes one char further, so it always terminates.
    pub fn find_all(&self, text: &str) -> Vec<(usize, usize)> {
        self.captures_all(text).into_iter().filter_map(|c| c.get(0)).collect()
    }

    pub fn captures(&self, text: &str) -> Option<Captures> {
        self.captures_at(text, 0)
    }

    pub fn captures_at(&self, text: &str, start: usize) -> Option<Captures> {
        let nslots = 2 * (self.groups + 1);
        self.run(text, start, nslots).map(|s| Captures {
            spans: (0..=self.groups).map(|g| if s[2 * g] == NONE || s[2 * g + 1] == NONE { None } else { Some((s[2 * g], s[2 * g + 1])) }).collect(),
        })
    }

    fn captures_all(&self, text: &str) -> Vec<Captures> {
        let mut out = Vec::new();
        let mut at = 0;
        while at <= text.len() {
            let Some(c) = self.captures_at(text, at) else { break };
            let (a, b) = c.get(0).expect("group 0 is always set");
            at = if b == a { b + text[b..].chars().next().map_or(1, char::len_utf8) } else { b };
            out.push(c);
        }
        out
    }

    /// Replace every match with `rep`, where `$0`…`$9` and `${n}` insert a
    /// group's text (empty when it did not take part), and `$$` is a `$`.
    pub fn replace_all(&self, text: &str, rep: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut last = 0;
        for c in self.captures_all(text) {
            let (a, b) = c.get(0).expect("group 0 is always set");
            out.push_str(&text[last..a]);
            expand(rep, &c, text, &mut out);
            last = b;
        }
        out.push_str(&text[last..]);
        out
    }

    /// The text between matches (like `str::split` with a pattern).
    pub fn split<'t>(&self, text: &'t str) -> Vec<&'t str> {
        let mut out = Vec::new();
        let mut last = 0;
        for (a, b) in self.find_all(text) {
            if a == b && (a == 0 || a == text.len()) {
                continue;
            }
            out.push(&text[last..a]);
            last = b;
        }
        out.push(&text[last..]);
        out
    }
}

fn expand(rep: &str, c: &Captures, text: &str, out: &mut String) {
    let cs: Vec<char> = rep.chars().collect();
    let mut i = 0;
    while i < cs.len() {
        if cs[i] == '$' && i + 1 < cs.len() {
            if cs[i + 1] == '$' {
                out.push('$');
                i += 2;
                continue;
            }
            if let Some(d) = cs[i + 1].to_digit(10) {
                out.push_str(c.text(text, d as usize).unwrap_or(""));
                i += 2;
                continue;
            }
            if cs[i + 1] == '{' {
                if let Some(close) = cs[i + 2..].iter().position(|&x| x == '}') {
                    let num: String = cs[i + 2..i + 2 + close].iter().collect();
                    if let Ok(g) = num.parse::<usize>() {
                        out.push_str(c.text(text, g).unwrap_or(""));
                        i += 3 + close;
                        continue;
                    }
                }
            }
        }
        out.push(cs[i]);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn re(p: &str) -> Regex {
        Regex::new(p).unwrap_or_else(|e| panic!("{p}: {e}"))
    }

    #[test]
    fn literals_classes_anchors_and_captures() {
        let r = re(r"^(\d{4})-(\d{2})-(\d{2})$");
        let c = r.captures("2026-12-09").unwrap();
        assert_eq!((c.get(0), c.get(1), c.get(2), c.get(3)), (Some((0, 10)), Some((0, 4)), Some((5, 7)), Some((8, 10))));
        assert!(r.captures("2026-12-09x").is_none());
        let kv = re(r"([a-z]+)=([0-9]+)");
        let c = kv.captures("foo bar=42 baz=99").unwrap();
        assert_eq!((c.text("foo bar=42 baz=99", 1), c.text("foo bar=42 baz=99", 2)), (Some("bar"), Some("42")));
        assert_eq!(kv.find_all("a=1 b=22 c"), vec![(0, 3), (4, 8)]);
        assert!(re("[^abc]").is_match("abcd") && !re("[^abc]").is_match("cab"));
        assert!(re(r"\bcat\b").is_match("a cat sat") && !re(r"\bcat\b").is_match("concatenate"));
        assert!(re(r"a\.b").is_match("a.b") && !re(r"a\.b").is_match("axb"));
        assert_eq!(re("x*").find("aaa"), Some((0, 0)));
        assert_eq!(re("é+").find("café é"), Some((3, 5)));
        // A match may start right after a newline.
        assert_eq!(re("b+").find("a\nbb"), Some((2, 4)));
    }

    #[test]
    fn leftmost_first_priority_greedy_and_lazy() {
        assert_eq!(re("a|ab").find("ab"), Some((0, 1)));
        assert_eq!(re("ab|a").find("ab"), Some((0, 2)));
        assert_eq!(re("a+").find("baaa"), Some((1, 4)));
        assert_eq!(re("a+?").find("baaa"), Some((1, 2)));
        assert_eq!(re("<.*>").find("<a><b>"), Some((0, 6)));
        assert_eq!(re("<.*?>").find("<a><b>"), Some((0, 3)));
        assert_eq!(re("a{2,3}").find_all("aaaaaaa"), vec![(0, 3), (3, 6)]);
        assert_eq!(re("(a)|b").captures("b").unwrap().get(1), None);
        assert_eq!(re("(a*)*").captures("aa").unwrap().get(0), Some((0, 2)));
    }

    #[test]
    fn replace_split_and_empty_matches() {
        assert_eq!(re(r"(\w+)@(\w+)").replace_all("ann@x bob@y", "$2:$1"), "x:ann y:bob");
        assert_eq!(re("a").replace_all("banana", "${0}$$"), "ba$$na$$na$$".replace("$$", "$"));
        assert_eq!(re("x*").replace_all("abc", "-"), "-a-b-c-");
        assert_eq!(re(r"\s*,\s*").split("a , b,c"), vec!["a", "b", "c"]);
        assert_eq!(re("").find_all("ab"), vec![(0, 0), (1, 1), (2, 2)]);
    }

    #[test]
    fn errors_are_reported_not_panicked() {
        for p in ["(", ")", "[a", "a**", "*a", "a{3,1}", "a{1001}", r"\q", "(?=a)", "^*"] {
            assert!(Regex::new(p).is_err(), "{p}");
        }
        assert!(Regex::new("(a{1000}){1000}").is_err(), "program-size cap");
        assert!(re("a{,3}").is_match("a{,3}"), "not a counted repetition: literal");
    }

    #[test]
    fn nested_quantifier_bomb_is_linear() {
        let text = "a".repeat(50_000);
        for p in ["(a+)+b", "^(a+)+b$", "(a|aa)*c", "(a*)*b"] {
            let r = re(p);
            let t = Instant::now();
            assert!(!r.is_match(&text));
            let ms = t.elapsed().as_millis();
            assert!(ms < 50, "{p} took {ms} ms on 50,000 `a`s");
        }
        let r = re("(a+)+b");
        let t = Instant::now();
        assert!(r.captures(&text).is_none());
        assert!(t.elapsed().as_millis() < 500, "captures on the bomb took {:?}", t.elapsed());
    }
}

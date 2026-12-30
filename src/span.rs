//! Source files, byte spans and line/column mapping.

use crate::sha256::sha256_hex;

/// Index of a file inside a [`SourceMap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct SourceId(pub u32);

/// Half-open UTF-8 byte range `[start, end)` within one source file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub const DUMMY: Span = Span { start: 0, end: 0 };

    pub fn new(start: usize, end: usize) -> Span {
        Span { start, end }
    }

    /// Smallest span covering both.
    pub fn to(self, other: Span) -> Span {
        Span { start: self.start.min(other.start), end: self.end.max(other.end) }
    }

    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// 1-based line and column (column counted in Unicode scalar values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineCol {
    pub line: usize,
    pub col: usize,
}

/// One loaded source file.
#[derive(Clone, Debug)]
pub struct SourceFile {
    pub id: SourceId,
    /// Display name (path or `<std>`).
    pub name: String,
    /// Module path, e.g. `[]` for the entry file, `["std"]` for the prelude.
    pub module: Vec<String>,
    pub text: String,
    lines: LineIndex,
    digest: String,
}

/// Where the lines of a text start.
#[derive(Clone, Debug)]
pub struct LineIndex {
    starts: Vec<usize>,
}

impl LineIndex {
    pub fn new(text: &str) -> LineIndex {
        let mut starts = vec![0];
        starts.extend(text.bytes().enumerate().filter(|&(_, b)| b == b'\n').map(|(i, _)| i + 1));
        LineIndex { starts }
    }

    /// The 0-based line holding byte `offset`.
    pub fn line(&self, offset: usize) -> usize {
        match self.starts.binary_search(&offset) {
            Ok(i) => i,
            Err(i) => i - 1,
        }
    }

    /// The byte offset where 0-based line `line` starts.
    pub fn start(&self, line: usize) -> Option<usize> {
        self.starts.get(line).copied()
    }

    /// How many lines the text has (at least one).
    pub fn count(&self) -> usize {
        self.starts.len()
    }

    /// The editor position of byte `offset` of `text` (the text indexed):
    /// a 0-based line and a column in UTF-16 code units, as LSP counts
    /// them, with a line's closing `\r` not counted.
    pub fn utf16_position(&self, text: &str, offset: usize) -> (usize, usize) {
        let mut offset = offset.min(text.len());
        while !text.is_char_boundary(offset) {
            offset -= 1;
        }
        let line = self.line(offset);
        let mut before = &text[self.starts[line]..offset];
        if matches!(text.as_bytes().get(offset), None | Some(b'\n')) {
            before = before.strip_suffix('\r').unwrap_or(before);
        }
        (line, before.encode_utf16().count())
    }
}

impl SourceFile {
    pub fn new(id: SourceId, name: impl Into<String>, module: Vec<String>, text: impl Into<String>) -> SourceFile {
        let text = text.into();
        let lines = LineIndex::new(&text);
        let digest = sha256_hex(text.as_bytes());
        SourceFile { id, name: name.into(), module, text, lines, digest }
    }

    /// Lowercase hex SHA-256 of the exact file bytes.
    pub fn sha256_digest(&self) -> &str {
        &self.digest
    }

    /// 1-based line holding byte `offset`, without counting the column.
    pub fn line(&self, offset: usize) -> usize {
        self.lines.line(offset.min(self.text.len())) + 1
    }

    pub fn line_col(&self, offset: usize) -> LineCol {
        let offset = offset.min(self.text.len());
        let line_idx = self.lines.line(offset);
        let start = self.lines.starts[line_idx];
        let col = self.text.get(start..offset).map(|s| s.chars().count()).unwrap_or(offset - start) + 1;
        LineCol { line: line_idx + 1, col }
    }

    /// Text of 1-based line `line` without the trailing newline.
    pub fn line_text(&self, line: usize) -> &str {
        if line == 0 || line > self.lines.count() {
            return "";
        }
        let start = self.lines.starts[line - 1];
        let end = self.lines.start(line).map(|e| e - 1).unwrap_or(self.text.len());
        let s = &self.text[start..end.max(start)];
        s.strip_suffix('\r').unwrap_or(s)
    }

    pub fn line_count(&self) -> usize {
        self.lines.count()
    }

    pub fn slice(&self, span: Span) -> &str {
        self.text.get(span.start..span.end.min(self.text.len())).unwrap_or("")
    }

    /// Byte offset of the start of the line containing `offset`.
    pub fn line_start_of(&self, offset: usize) -> usize {
        self.lines.starts[self.lines.line(offset.min(self.text.len()))]
    }
}

/// All files of one compilation.
#[derive(Clone, Debug, Default)]
pub struct SourceMap {
    files: Vec<SourceFile>,
}

impl SourceMap {
    pub fn new() -> SourceMap {
        SourceMap { files: Vec::new() }
    }

    pub fn add(&mut self, name: impl Into<String>, module: Vec<String>, text: impl Into<String>) -> SourceId {
        let id = SourceId(self.files.len() as u32);
        self.files.push(SourceFile::new(id, name, module, text));
        id
    }

    pub fn get(&self, id: SourceId) -> &SourceFile {
        &self.files[id.0 as usize]
    }

    pub fn files(&self) -> &[SourceFile] {
        &self.files
    }

    pub fn find_by_name(&self, name: &str) -> Option<SourceId> {
        self.files.iter().find(|f| f.name == name).map(|f| f.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_col_mapping() {
        let f = SourceFile::new(SourceId(0), "t", vec![], "ab\ncdé\nx");
        assert_eq!(f.line_col(0), LineCol { line: 1, col: 1 });
        assert_eq!(f.line_col(3), LineCol { line: 2, col: 1 });
        assert_eq!(f.line_col(7), LineCol { line: 2, col: 4 });
        assert_eq!(f.line_text(2), "cdé");
        assert_eq!(f.line_text(3), "x");
    }
}

//! `std::csv`: RFC 4180 CSV, streamed one record at a time.
//!
//! [`Reader`] buffers input and builds one record at a time. Field storage
//! also grows with the number of fields, including empty fields. A fold's
//! accumulator or a caller collecting records may retain additional data.
//! Quoted fields may contain the delimiter, `""` escapes and line breaks;
//! records end at `\n`, `\r\n` or a lone `\r`. Malformed input (a stray quote
//! inside an unquoted field, text after a closing quote, an unterminated
//! quote at end of input, invalid UTF-8) is an error carrying its 1-based
//! line and record numbers, never a silently repaired field.
//! [`fold_lines`] and [`fold_chunks`] are the same bounded-memory fold over
//! plain lines and fixed-size byte chunks.

use std::fmt;
use std::io::{self, BufRead, BufReader, Read};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CsvOptions<D = u8> {
    pub delimiter: D,
    /// Field byte budget. Separators and field allocation overhead are excluded.
    pub max_record_bytes: usize,
    /// Require every record to have as many fields as the first.
    pub strict_width: bool,
}

impl Default for CsvOptions {
    fn default() -> Self {
        CsvOptions { delimiter: b',', max_record_bytes: 1 << 20, strict_width: false }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CsvError {
    /// `E_CSV_DELIMITER`, `E_CSV_QUOTE`, `E_CSV_EOF_IN_QUOTE`, `E_CSV_TOO_LONG`, `E_CSV_WIDTH`, `E_CSV_UTF8`, `E_IO`.
    pub code: &'static str,
    /// 1-based physical line where the problem was found.
    pub line: usize,
    /// 1-based record number.
    pub record: usize,
    pub message: String,
}

impl fmt::Display for CsvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error[{}] line {}, record {}: {}", self.code, self.line, self.record, self.message)
    }
}

impl std::error::Error for CsvError {}

fn bad_delimiter() -> CsvError {
    CsvError { code: "E_CSV_DELIMITER", line: 1, record: 1, message: "expected one Unicode scalar other than double quote, CR or LF".into() }
}

/// Keep ASCII byte callers and accept Unicode delimiters as UTF-8 text.
pub trait Delimiter: Copy {
    fn scalar(self) -> Result<char, CsvError>;
}

impl Delimiter for &str {
    fn scalar(self) -> Result<char, CsvError> {
        let mut chars = self.chars();
        match (chars.next(), chars.next()) {
            (Some(c), None) if !matches!(c, '"' | '\r' | '\n') => Ok(c),
            _ => Err(bad_delimiter()),
        }
    }
}

impl Delimiter for u8 {
    fn scalar(self) -> Result<char, CsvError> {
        std::str::from_utf8(&[self]).map_err(|_| bad_delimiter())?.scalar()
    }
}

impl CsvOptions {
    pub fn with_delimiter(self, delimiter: &str) -> CsvOptions<&str> {
        CsvOptions { delimiter, max_record_bytes: self.max_record_bytes, strict_width: self.strict_width }
    }
}

/// A streaming RFC 4180 reader.
pub struct Reader<R: Read, D = u8> {
    input: BufReader<R>,
    opts: CsvOptions<D>,
    line: usize,
    record: usize,
    width: Option<usize>,
    done: bool,
}

impl<R: Read, D: Delimiter> Reader<R, D> {
    pub fn new(input: R, opts: CsvOptions<D>) -> Reader<R, D> {
        Reader { input: BufReader::new(input), opts, line: 1, record: 0, width: None, done: false }
    }

    fn err(&self, code: &'static str, message: impl Into<String>) -> CsvError {
        CsvError { code, line: self.line, record: self.record, message: message.into() }
    }

    fn next_byte(&mut self) -> Result<Option<u8>, CsvError> {
        let buf = self.input.fill_buf().map_err(|e| CsvError { code: "E_IO", line: self.line, record: self.record, message: e.to_string() })?;
        let Some(&b) = buf.first() else { return Ok(None) };
        self.input.consume(1);
        Ok(Some(b))
    }

    fn peek_byte(&mut self) -> Result<Option<u8>, CsvError> {
        let buf = self.input.fill_buf().map_err(|e| CsvError { code: "E_IO", line: self.line, record: self.record, message: e.to_string() })?;
        Ok(buf.first().copied())
    }

    // A scalar may straddle several refills, even in the delimiter itself.
    fn next_scalar(&mut self) -> Result<Option<char>, CsvError> {
        let Some(first) = self.next_byte()? else { return Ok(None) };
        let n = match first {
            0..=127 => return Ok(Some(first as char)),
            0xc2..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf4 => 4,
            _ => return Err(self.err("E_CSV_UTF8", "field is not valid UTF-8")),
        };
        let mut bytes = [first; 4];
        for byte in &mut bytes[1..n] {
            *byte = self.next_byte()?.ok_or_else(|| self.err("E_CSV_UTF8", "truncated UTF-8 scalar"))?;
        }
        std::str::from_utf8(&bytes[..n]).map(|s| s.chars().next()).map_err(|_| self.err("E_CSV_UTF8", "field is not valid UTF-8"))
    }

    /// The next record, `None` at end of input.
    pub fn read_record(&mut self) -> Result<Option<Vec<String>>, CsvError> {
        if self.done {
            return Ok(None);
        }
        let d = self.opts.delimiter.scalar()?;
        if self.peek_byte()?.is_none() {
            self.done = true;
            return Ok(None);
        }
        self.record += 1;
        let start_line = self.line;
        let mut fields = Vec::new();
        let mut size = 0usize;
        loop {
            let mut field = String::new();
            let quoted = self.peek_byte()? == Some(b'"');
            if quoted {
                self.next_byte()?;
            }
            let separator = loop {
                let Some(c) = self.next_scalar()? else {
                    if quoted {
                        return Err(CsvError { code: "E_CSV_EOF_IN_QUOTE", line: start_line, record: self.record, message: "quoted field is not closed before end of input".into() });
                    }
                    break None;
                };
                if !quoted && (c == d || c == '\n' || c == '\r') {
                    break Some(c);
                }
                if !quoted && c == '"' {
                    return Err(self.err("E_CSV_QUOTE", "a quote inside an unquoted field (quote the whole field and double the quote)"));
                }
                size += c.len_utf8();
                if size > self.opts.max_record_bytes {
                    return Err(self.err("E_CSV_TOO_LONG", format!("record exceeds {} bytes", self.opts.max_record_bytes)));
                }
                if c == '"' {
                    if self.peek_byte()? != Some(b'"') {
                        break self.next_scalar()?;
                    }
                    self.next_byte()?;
                }
                if c == '\n' || (c == '\r' && self.peek_byte()? != Some(b'\n')) {
                    self.line += 1;
                }
                field.push(c);
            };
            fields.push(field);
            match separator {
                Some(c) if c == d => continue,
                Some('\r' | '\n') => {
                    if separator == Some('\r') && self.peek_byte()? == Some(b'\n') {
                        self.next_byte()?;
                    }
                    self.line += 1;
                }
                None => self.done = true,
                Some(other) => return Err(self.err("E_CSV_QUOTE", format!("unexpected `{other}` after a closing quote"))),
            }
            return self.end_record(fields);
        }
    }

    fn end_record(&mut self, fields: Vec<String>) -> Result<Option<Vec<String>>, CsvError> {
        if self.opts.strict_width {
            match self.width {
                None => self.width = Some(fields.len()),
                Some(w) if w != fields.len() => {
                    return Err(CsvError { code: "E_CSV_WIDTH", line: self.line.saturating_sub(1).max(1), record: self.record, message: format!("{} fields, the first record has {}", fields.len(), w) });
                }
                Some(_) => {}
            }
        }
        Ok(Some(fields))
    }
}

impl<R: Read, D: Delimiter> Iterator for Reader<R, D> {
    type Item = Result<Vec<String>, CsvError>;
    fn next(&mut self) -> Option<Self::Item> {
        match self.read_record() {
            Ok(Some(r)) => Some(Ok(r)),
            Ok(None) => None,
            Err(e) => {
                self.done = true;
                Some(Err(e))
            }
        }
    }
}

/// Parse a whole document.
pub fn parse(text: &str, opts: &CsvOptions<impl Delimiter>) -> Result<Vec<Vec<String>>, CsvError> {
    Reader::new(text.as_bytes(), opts.clone()).collect()
}

/// Whether a fold continues.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Flow<S> {
    Continue(S),
    Stop(S),
}

/// Fold over records one at a time; `f` may stop early.
pub fn fold_records<R: Read, S>(input: R, opts: &CsvOptions<impl Delimiter>, init: S, mut f: impl FnMut(S, usize, Vec<String>) -> Flow<S>) -> Result<S, CsvError> {
    let mut r = Reader::new(input, opts.clone());
    let mut acc = init;
    while let Some(rec) = r.read_record()? {
        match f(acc, r.record, rec) {
            Flow::Continue(s) => acc = s,
            Flow::Stop(s) => return Ok(s),
        }
    }
    Ok(acc)
}

/// RFC 4180 field quoting: quote when the field holds the delimiter, a
/// quote, a line break or leading/trailing space; double inner quotes.
fn quote_valid(field: &str, delimiter: char) -> String {
    if field.contains([delimiter, '"', '\n', '\r']) || field.starts_with(' ') || field.ends_with(' ') {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

pub fn try_quote_field(field: &str, delimiter: impl Delimiter) -> Result<String, CsvError> {
    Ok(quote_valid(field, delimiter.scalar()?))
}

pub fn quote_field(field: &str, delimiter: impl Delimiter) -> String {
    try_quote_field(field, delimiter).unwrap_or_else(|e| panic!("{e}"))
}

pub fn try_format_record<S: AsRef<str>>(fields: &[S], delimiter: impl Delimiter) -> Result<String, CsvError> {
    let d = delimiter.scalar()?;
    let mut out = fields.iter().map(|f| quote_valid(f.as_ref(), d)).collect::<Vec<_>>().join(&d.to_string());
    out.push_str("\r\n");
    Ok(out)
}

/// One CRLF-terminated record. Use try_format_record for untrusted delimiters.
pub fn format_record<S: AsRef<str>>(fields: &[S], delimiter: impl Delimiter) -> String {
    try_format_record(fields, delimiter).unwrap_or_else(|e| panic!("{e}"))
}

/// A writer that emits one CRLF-terminated record per call.
pub struct Writer<W: io::Write, D = u8> {
    out: W,
    delimiter: D,
}

impl<W: io::Write, D: Delimiter> Writer<W, D> {
    pub fn new(out: W, delimiter: D) -> Writer<W, D> {
        Writer { out, delimiter }
    }

    pub fn write_record<S: AsRef<str>>(&mut self, fields: &[S]) -> io::Result<()> {
        let text = try_format_record(fields, self.delimiter).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        self.out.write_all(text.as_bytes())
    }

    pub fn into_inner(self) -> W {
        self.out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LineError {
    /// `E_LINE_TOO_LONG`, `E_LINE_UTF8` or `E_IO`.
    pub code: &'static str,
    pub line: usize,
    pub message: String,
}

impl fmt::Display for LineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error[{}] line {}: {}", self.code, self.line, self.message)
    }
}

impl std::error::Error for LineError {}

/// Fold over the lines of `input` (without their `\n` / `\r\n`), holding
/// at most one line of `max_line_bytes` in memory; `f` gets the 1-based
/// line number and may stop early.
pub fn fold_lines<R: Read, S>(input: R, max_line_bytes: usize, init: S, mut f: impl FnMut(S, usize, &str) -> Flow<S>) -> Result<S, LineError> {
    let mut r = BufReader::new(input);
    let mut acc = init;
    let mut line_no = 0usize;
    let mut buf: Vec<u8> = Vec::new();
    loop {
        buf.clear();
        line_no += 1;
        // Read at most max_line_bytes + 1 bytes so an over-long line is
        // detected without buffering it whole.
        let n = (&mut r).take(max_line_bytes as u64 + 1).read_until(b'\n', &mut buf).map_err(|e| LineError { code: "E_IO", line: line_no, message: e.to_string() })?;
        if n == 0 {
            return Ok(acc);
        }
        let ended = buf.last() == Some(&b'\n');
        if ended {
            buf.pop();
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
        }
        if buf.len() > max_line_bytes || (!ended && n > max_line_bytes) {
            return Err(LineError { code: "E_LINE_TOO_LONG", line: line_no, message: format!("line exceeds {max_line_bytes} bytes") });
        }
        let s = std::str::from_utf8(&buf).map_err(|_| LineError { code: "E_LINE_UTF8", line: line_no, message: "line is not valid UTF-8".into() })?;
        match f(acc, line_no, s) {
            Flow::Continue(next) => acc = next,
            Flow::Stop(done) => return Ok(done),
        }
    }
}

/// Fold over `input` in chunks of at most `chunk_size` bytes (the last may
/// be shorter); `f` gets the 0-based byte offset of each chunk.
pub fn fold_chunks<R: Read, S>(mut input: R, chunk_size: usize, init: S, mut f: impl FnMut(S, u64, &[u8]) -> Flow<S>) -> io::Result<S> {
    assert!(chunk_size > 0, "chunk_size must be positive");
    let mut buf = vec![0u8; chunk_size];
    let mut acc = init;
    let mut offset = 0u64;
    loop {
        let mut filled = 0;
        while filled < chunk_size {
            match input.read(&mut buf[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        if filled == 0 {
            return Ok(acc);
        }
        match f(acc, offset, &buf[..filled]) {
            Flow::Continue(next) => acc = next,
            Flow::Stop(done) => return Ok(done),
        }
        offset += filled as u64;
        if filled < chunk_size {
            return Ok(acc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Vec<Vec<String>> {
        parse(s, &CsvOptions::default()).unwrap_or_else(|e| panic!("{s:?}: {e}"))
    }

    fn rows(r: &[&[&str]]) -> Vec<Vec<String>> {
        r.iter().map(|x| x.iter().map(|s| s.to_string()).collect()).collect()
    }

    #[test]
    fn rfc4180_fields() {
        assert_eq!(p("a,b,c\r\n1,2,3\r\n"), rows(&[&["a", "b", "c"], &["1", "2", "3"]]));
        assert_eq!(p("a,b\n1,2"), rows(&[&["a", "b"], &["1", "2"]]));
        assert_eq!(p("\"a,b\",\"say \"\"hi\"\"\",\"x\r\ny\"\n"), rows(&[&["a,b", "say \"hi\"", "x\r\ny"]]));
        assert_eq!(p("a,,\n,\n"), rows(&[&["a", "", ""], &["", ""]]));
        assert_eq!(p("a,"), rows(&[&["a", ""]]));
        assert_eq!(p("\"\"\n"), rows(&[&[""]]));
        assert_eq!(p(""), Vec::<Vec<String>>::new());
        assert_eq!(p("x\ry\r"), rows(&[&["x"], &["y"]]));
        assert_eq!(p("é,ü\n"), rows(&[&["é", "ü"]]));
        let tab = CsvOptions { delimiter: b'\t', ..CsvOptions::default() };
        assert_eq!(parse("a\tb,c\n", &tab).unwrap(), rows(&[&["a", "b,c"]]));
    }

    #[test]
    fn reject_invalid_delimiters_before_io() {
        for d in ["", "||", "\"", "\r", "\n", "\r\n", "e\u{301}", "🙂🙂"] {
            let opts = CsvOptions::default().with_delimiter(d);
            assert_eq!(parse("", &opts).unwrap_err(), bad_delimiter());
            assert_eq!(parse("a\n", &opts).unwrap_err(), bad_delimiter());
            assert_eq!(try_quote_field("a", d).unwrap_err(), bad_delimiter());
            assert_eq!(try_format_record::<&str>(&[], d).unwrap_err(), bad_delimiter());
            let mut w = Writer::new(Vec::new(), d);
            assert_eq!(w.write_record(&["a", "b"]).unwrap_err().kind(), io::ErrorKind::InvalidInput);
            assert!(w.into_inner().is_empty());
        }
        for delimiter in [b'"', b'\r', b'\n', 0xff] {
            let opts = CsvOptions { delimiter, ..CsvOptions::default() };
            assert_eq!(parse("a", &opts).unwrap_err(), bad_delimiter());
            assert_eq!(try_format_record(&["a"], delimiter).unwrap_err(), bad_delimiter());
        }
    }

    #[test]
    fn unicode_separator_across_single_byte_reads() {
        struct OneByte<'a>(&'a [u8]);
        impl Read for OneByte<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let n = buf.len().min(1);
                self.0.read(&mut buf[..n])
            }
        }
        let rec = ["猫", "a🙂b", "x\"y", ""];
        let text = format_record(&rec, "🙂");
        assert_eq!(text, "猫🙂\"a🙂b\"🙂\"x\"\"y\"🙂\r\n");
        assert_eq!(quote_field("a🙂b", "🙂"), "\"a🙂b\"");
        let opts = CsvOptions::default().with_delimiter("🙂");
        let input = OneByte(text.as_bytes());
        let records = Reader::new(input, opts.clone()).collect::<Result<Vec<_>, _>>().unwrap();
        assert_eq!(records, rows(&[&rec]));
        assert_eq!(parse(&text, &opts).unwrap(), records);
        assert_eq!(parse("😄🙂\"x\"🙂", &opts).unwrap(), rows(&[&["😄", "x", ""]]));
        assert_eq!(parse_bytes(b"\xf0\x9f\x99").unwrap_err().code, "E_CSV_UTF8");
        assert_eq!(parse_bytes(b"\xed\xa0\x80").unwrap_err().code, "E_CSV_UTF8");
    }

    #[test]
    fn malformed_input_is_an_error_with_a_position() {
        let e = parse("ok\nba\"d\n", &CsvOptions::default()).unwrap_err();
        assert_eq!((e.code, e.line, e.record), ("E_CSV_QUOTE", 2, 2));
        let e = parse("a\n\"open\nstill", &CsvOptions::default()).unwrap_err();
        assert_eq!((e.code, e.line), ("E_CSV_EOF_IN_QUOTE", 2));
        assert_eq!(parse("\"a\"b\n", &CsvOptions::default()).unwrap_err().code, "E_CSV_QUOTE");
        let small = CsvOptions { max_record_bytes: 8, ..CsvOptions::default() };
        assert_eq!(parse("0123456789\n", &small).unwrap_err().code, "E_CSV_TOO_LONG");
        let strict = CsvOptions { strict_width: true, ..CsvOptions::default() };
        assert_eq!(parse("a,b\n1\n", &strict).unwrap_err().code, "E_CSV_WIDTH");
        assert_eq!(parse("\u{ff}", &CsvOptions::default()).unwrap_or_default().len(), 1, "valid UTF-8 char");
        assert_eq!(parse_bytes(b"\xff,a\n").unwrap_err().code, "E_CSV_UTF8");
    }

    fn parse_bytes(b: &[u8]) -> Result<Vec<Vec<String>>, CsvError> {
        Reader::new(b, CsvOptions::default()).collect()
    }

    #[test]
    fn writer_round_trips() {
        let recs = rows(&[&["plain", "with,comma", "with \"quote\"", "multi\nline", " pad", ""]]);
        let mut w = Writer::new(Vec::new(), b',');
        for r in &recs {
            w.write_record(r).unwrap();
        }
        let text = String::from_utf8(w.into_inner()).unwrap();
        assert_eq!(text, "plain,\"with,comma\",\"with \"\"quote\"\"\",\"multi\nline\",\" pad\",\r\n");
        assert_eq!(p(&text), recs);
    }

    #[test]
    fn streaming_folds_stop_early_and_bound_memory() {
        let n = fold_records("a\nb\nc\nd\n".as_bytes(), &CsvOptions::default(), 0, |acc, i, _| if i == 3 { Flow::Stop(acc + 100) } else { Flow::Continue(acc + 1) }).unwrap();
        assert_eq!(n, 102);
        let lines = fold_lines("one\r\ntwo\nthree".as_bytes(), 16, Vec::new(), |mut v, no, l| {
            v.push(format!("{no}:{l}"));
            Flow::Continue(v)
        })
        .unwrap();
        assert_eq!(lines, vec!["1:one", "2:two", "3:three"]);
        let e = fold_lines("short\nthis line is too long\n".as_bytes(), 8, (), |_, _, _| Flow::Continue(())).unwrap_err();
        assert_eq!((e.code, e.line), ("E_LINE_TOO_LONG", 2));
        let sizes = fold_chunks(&[7u8; 10][..], 4, Vec::new(), |mut v, off, c| {
            v.push((off, c.len()));
            Flow::Continue(v)
        })
        .unwrap();
        assert_eq!(sizes, vec![(0, 4), (4, 4), (8, 2)]);
    }
}

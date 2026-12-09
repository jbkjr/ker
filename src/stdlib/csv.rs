//! `std::csv`: RFC 4180 CSV, streamed in bounded memory.
//!
//! [`Reader`] pulls one record at a time from any `io::Read`, holding at
//! most one record (capped by [`CsvOptions::max_record_bytes`]) in memory.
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
pub struct CsvOptions {
    pub delimiter: u8,
    /// Longest record accepted, in bytes (a guard against unbounded input).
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
    /// `E_CSV_QUOTE`, `E_CSV_EOF_IN_QUOTE`, `E_CSV_TOO_LONG`, `E_CSV_WIDTH`, `E_CSV_UTF8`, `E_IO`.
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

/// A streaming RFC 4180 reader.
pub struct Reader<R: Read> {
    input: BufReader<R>,
    opts: CsvOptions,
    line: usize,
    record: usize,
    width: Option<usize>,
    done: bool,
}

impl<R: Read> Reader<R> {
    pub fn new(input: R, opts: CsvOptions) -> Reader<R> {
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

    fn finish_field(&self, field: Vec<u8>, out: &mut Vec<String>) -> Result<(), CsvError> {
        let s = String::from_utf8(field).map_err(|_| self.err("E_CSV_UTF8", "field is not valid UTF-8"))?;
        out.push(s);
        Ok(())
    }

    /// The next record, `None` at end of input.
    pub fn read_record(&mut self) -> Result<Option<Vec<String>>, CsvError> {
        if self.done {
            return Ok(None);
        }
        let Some(first) = self.peek_byte()? else {
            self.done = true;
            return Ok(None);
        };
        let _ = first;
        self.record += 1;
        let start_line = self.line;
        let mut fields = Vec::new();
        let mut field: Vec<u8> = Vec::new();
        let mut size = 0usize;
        let d = self.opts.delimiter;
        loop {
            // Start of a field.
            if self.peek_byte()? == Some(b'"') {
                self.next_byte()?;
                loop {
                    let Some(b) = self.next_byte()? else {
                        return Err(CsvError { code: "E_CSV_EOF_IN_QUOTE", line: start_line, record: self.record, message: "quoted field is not closed before end of input".into() });
                    };
                    size += 1;
                    if size > self.opts.max_record_bytes {
                        return Err(self.err("E_CSV_TOO_LONG", format!("record exceeds {} bytes", self.opts.max_record_bytes)));
                    }
                    if b == b'"' {
                        if self.peek_byte()? == Some(b'"') {
                            self.next_byte()?;
                            field.push(b'"');
                            continue;
                        }
                        break;
                    }
                    if b == b'\n' || (b == b'\r' && self.peek_byte()? != Some(b'\n')) {
                        self.line += 1;
                    }
                    field.push(b);
                }
                // After a closing quote: delimiter, line end or input end.
                match self.next_byte()? {
                    Some(b) if b == d => {
                        self.finish_field(std::mem::take(&mut field), &mut fields)?;
                        continue;
                    }
                    Some(b'\n') => break,
                    Some(b'\r') => {
                        if self.peek_byte()? == Some(b'\n') {
                            self.next_byte()?;
                        }
                        break;
                    }
                    None => break,
                    Some(other) => return Err(self.err("E_CSV_QUOTE", format!("unexpected `{}` after a closing quote", other as char))),
                }
            }
            // Unquoted field.
            loop {
                match self.next_byte()? {
                    None => {
                        self.done = true;
                        break;
                    }
                    Some(b) if b == d => {
                        self.finish_field(std::mem::take(&mut field), &mut fields)?;
                        break;
                    }
                    Some(b'\n') => {
                        self.finish_field(std::mem::take(&mut field), &mut fields)?;
                        self.line += 1;
                        return self.end_record(fields);
                    }
                    Some(b'\r') => {
                        if self.peek_byte()? == Some(b'\n') {
                            self.next_byte()?;
                        }
                        self.finish_field(std::mem::take(&mut field), &mut fields)?;
                        self.line += 1;
                        return self.end_record(fields);
                    }
                    Some(b'"') => return Err(self.err("E_CSV_QUOTE", "a quote inside an unquoted field (quote the whole field and double the quote)")),
                    Some(b) => {
                        size += 1;
                        if size > self.opts.max_record_bytes {
                            return Err(self.err("E_CSV_TOO_LONG", format!("record exceeds {} bytes", self.opts.max_record_bytes)));
                        }
                        field.push(b);
                    }
                }
            }
            if self.done {
                self.finish_field(std::mem::take(&mut field), &mut fields)?;
                return self.end_record(fields);
            }
            // A delimiter ended the field: the next one starts (it may be quoted).
            if self.peek_byte()?.is_none() {
                // `a,` at end of input: a final empty field.
                fields.push(String::new());
                self.done = true;
                return self.end_record(fields);
            }
        }
        self.line += 1;
        self.finish_field(field, &mut fields)?;
        self.end_record(fields)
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

impl<R: Read> Iterator for Reader<R> {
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
pub fn parse(text: &str, opts: &CsvOptions) -> Result<Vec<Vec<String>>, CsvError> {
    Reader::new(text.as_bytes(), opts.clone()).collect()
}

/// Whether a fold continues.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Flow<S> {
    Continue(S),
    Stop(S),
}

/// Fold over records in bounded memory; `f` may stop early.
pub fn fold_records<R: Read, S>(input: R, opts: &CsvOptions, init: S, mut f: impl FnMut(S, usize, Vec<String>) -> Flow<S>) -> Result<S, CsvError> {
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
pub fn quote_field(field: &str, delimiter: u8) -> String {
    let needs = field.bytes().any(|b| b == delimiter || b == b'"' || b == b'\n' || b == b'\r') || field.starts_with(' ') || field.ends_with(' ');
    if needs {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

/// One record, CRLF-terminated (RFC 4180 §2).
pub fn format_record<S: AsRef<str>>(fields: &[S], delimiter: u8) -> String {
    let mut out = fields.iter().map(|f| quote_field(f.as_ref(), delimiter)).collect::<Vec<_>>().join(&(delimiter as char).to_string());
    out.push_str("\r\n");
    out
}

/// A writer that emits one CRLF-terminated record per call.
pub struct Writer<W: io::Write> {
    out: W,
    delimiter: u8,
}

impl<W: io::Write> Writer<W> {
    pub fn new(out: W, delimiter: u8) -> Writer<W> {
        Writer { out, delimiter }
    }

    pub fn write_record<S: AsRef<str>>(&mut self, fields: &[S]) -> io::Result<()> {
        self.out.write_all(format_record(fields, self.delimiter).as_bytes())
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

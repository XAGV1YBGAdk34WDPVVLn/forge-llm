//! Strict incremental JSON-Schema grammar state machine.
//!
//! Enforces `type` (`object`, `array`, `string`, `integer`, `number`, `boolean`, `null`),
//! `properties`, `required`, `additionalProperties`, `items`, `enum`, `const`, and `$ref`/`$defs`
//! at the byte level during token sampling.

use std::collections::{BTreeMap, BTreeSet};

use super::json::JsonGrammarState;

#[derive(Debug, Clone)]
enum SchemaNode {
    Any,
    Null,
    Boolean { allowed: Option<Vec<bool>> },
    Integer { allowed: Option<Vec<String>> },
    Number { allowed: Option<Vec<String>> },
    String { allowed: Option<Vec<String>> },
    Array { items: Box<SchemaNode> },
    Object {
        properties: BTreeMap<String, SchemaNode>,
        required: BTreeSet<String>,
        additional_properties: bool,
    },
}

impl SchemaNode {
    fn compile(val: &serde_json::Value, root: &serde_json::Value, depth: usize) -> Result<Self, String> {
        if depth > 24 {
            return Ok(Self::Any);
        }
        let Some(obj) = val.as_object() else {
            return Ok(Self::Any);
        };
        // Resolve local `$ref` (`#/$defs/Foo` or `#/definitions/Foo`).
        if let Some(ref_str) = obj.get("$ref").and_then(|v| v.as_str()) {
            if let Some(target) = resolve_ref(root, ref_str) {
                return Self::compile(target, root, depth + 1);
            }
            return Err(format!("unresolved JSON schema $ref: {ref_str}"));
        }
        // Handle `const` / `enum`.
        if let Some(c) = obj.get("const") {
            return Ok(Self::from_enum_values(std::slice::from_ref(c)));
        }
        if let Some(arr) = obj.get("enum").and_then(|v| v.as_array())
            && !arr.is_empty()
        {
            return Ok(Self::from_enum_values(arr));
        }

        let ty = obj.get("type").and_then(|v| v.as_str()).unwrap_or_else(|| {
            if obj.contains_key("properties") {
                "object"
            } else if obj.contains_key("items") {
                "array"
            } else {
                "any"
            }
        });

        match ty {
            "null" => Ok(Self::Null),
            "boolean" => Ok(Self::Boolean { allowed: None }),
            "integer" => Ok(Self::Integer { allowed: None }),
            "number" => Ok(Self::Number { allowed: None }),
            "string" => Ok(Self::String { allowed: None }),
            "array" => {
                let items = match obj.get("items") {
                    Some(it) => Self::compile(it, root, depth + 1)?,
                    None => Self::Any,
                };
                Ok(Self::Array { items: Box::new(items) })
            }
            "object" => {
                let mut properties = BTreeMap::new();
                if let Some(props) = obj.get("properties").and_then(|v| v.as_object()) {
                    for (k, v) in props {
                        properties.insert(k.clone(), Self::compile(v, root, depth + 1)?);
                    }
                }
                let mut required = BTreeSet::new();
                if let Some(req) = obj.get("required").and_then(|v| v.as_array()) {
                    for r in req {
                        if let Some(s) = r.as_str() {
                            required.insert(s.to_string());
                        }
                    }
                }
                let additional_properties = match obj.get("additionalProperties") {
                    Some(serde_json::Value::Bool(b)) => *b,
                    Some(_) => true,
                    None => properties.is_empty(),
                };
                Ok(Self::Object {
                    properties,
                    required,
                    additional_properties,
                })
            }
            _ => Ok(Self::Any),
        }
    }

    fn from_enum_values(vals: &[serde_json::Value]) -> Self {
        if vals.iter().all(|v| v.is_string()) {
            let allowed = vals
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            return Self::String { allowed: Some(allowed) };
        }
        if vals.iter().all(|v| v.is_boolean()) {
            let allowed = vals.iter().filter_map(|v| v.as_bool()).collect();
            return Self::Boolean { allowed: Some(allowed) };
        }
        if vals.iter().all(|v| v.is_i64() || v.is_u64()) {
            let allowed = vals.iter().map(|v| v.to_string()).collect();
            return Self::Integer { allowed: Some(allowed) };
        }
        if vals.iter().all(|v| v.is_number()) {
            let allowed = vals.iter().map(|v| v.to_string()).collect();
            return Self::Number { allowed: Some(allowed) };
        }
        if vals.iter().all(|v| v.is_null()) {
            return Self::Null;
        }
        Self::Any
    }
}

fn resolve_ref<'a>(root: &'a serde_json::Value, ref_str: &str) -> Option<&'a serde_json::Value> {
    let path = ref_str.strip_prefix("#/")?;
    let mut cur = root;
    for seg in path.split('/') {
        cur = cur.get(seg)?;
    }
    Some(cur)
}

#[derive(Debug, Clone)]
enum Frame {
    ExpectValue(SchemaNode),
    InObject {
        properties: BTreeMap<String, SchemaNode>,
        required: BTreeSet<String>,
        additional_properties: bool,
        seen: BTreeSet<String>,
        stage: ObjStage,
        key_buf: String,
    },
    InArray {
        items: SchemaNode,
        stage: ArrStage,
    },
    InAny(JsonGrammarState),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ObjStage {
    KeyOrEnd,
    Key,
    Colon,
    CommaOrEnd,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ArrStage {
    ValueOrEnd,
    Value,
    CommaOrEnd,
}

#[derive(Debug, Clone)]
enum Lex {
    Ready,
    InKeyString {
        escape: bool,
        unicode_rem: u8,
        buf: String,
    },
    InString {
        escape: bool,
        unicode_rem: u8,
        buf: String,
        allowed: Option<Vec<String>>,
    },
    InNumber {
        integer_only: bool,
        has_dot: bool,
        has_exp: bool,
        need_digit: bool,
        buf: String,
        allowed: Option<Vec<String>>,
    },
    InLiteral {
        target: &'static [u8],
        pos: usize,
    },
    Done,
}

/// Incremental byte-level strict JSON-Schema state machine.
#[derive(Debug, Clone)]
pub struct JsonSchemaGrammarState {
    stack: Vec<Frame>,
    lex: Lex,
}

impl JsonSchemaGrammarState {
    pub fn from_schema(schema: &serde_json::Value) -> Result<Self, String> {
        let root = SchemaNode::compile(schema, schema, 0)?;
        Ok(Self {
            stack: vec![Frame::ExpectValue(root)],
            lex: Lex::Ready,
        })
    }

    pub fn is_complete(&self) -> bool {
        if !self.stack.is_empty() {
            return false;
        }
        match &self.lex {
            Lex::Done => true,
            Lex::InNumber { need_digit: false, buf, allowed, .. } => {
                allowed.as_ref().is_none_or(|opts| opts.iter().any(|o| o == buf))
            }
            _ => false,
        }
    }

    fn finish_value(&mut self) {
        if self.stack.is_empty() {
            self.lex = Lex::Done;
        } else {
            self.lex = Lex::Ready;
        }
    }

    fn key_prefix_allowed(
        properties: &BTreeMap<String, SchemaNode>,
        seen: &BTreeSet<String>,
        additional: bool,
        prefix: &str,
        exact: bool,
    ) -> bool {
        if exact {
            if seen.contains(prefix) {
                return false;
            }
            return additional || properties.contains_key(prefix);
        }
        if additional {
            return true;
        }
        properties
            .keys()
            .any(|k| !seen.contains(k) && k.starts_with(prefix))
    }

    pub fn step_byte(&mut self, b: u8) -> bool {
        // Delegate straight to RFC 8259 JSON if top of stack is `InAny`.
        if let Some(Frame::InAny(sub)) = self.stack.last_mut() {
            if sub.is_complete() {
                self.stack.pop();
                self.finish_value();
                return self.step_byte(b);
            }
            if !sub.step_byte(b) {
                return false;
            }
            if sub.is_complete() {
                self.stack.pop();
                self.finish_value();
            }
            return true;
        }

        // Advance active lexical state first.
        match self.lex.clone() {
            Lex::Done => return matches!(b, b' ' | b'\t' | b'\r' | b'\n'),
            Lex::InKeyString { escape, unicode_rem, mut buf } => {
                if unicode_rem > 0 {
                    if !b.is_ascii_hexdigit() {
                        return false;
                    }
                    buf.push(b as char);
                    self.lex = Lex::InKeyString { escape: false, unicode_rem: unicode_rem - 1, buf };
                    return true;
                }
                if escape {
                    if b == b'u' {
                        self.lex = Lex::InKeyString { escape: false, unicode_rem: 4, buf };
                        return true;
                    }
                    if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                        buf.push(b as char);
                        self.lex = Lex::InKeyString { escape: false, unicode_rem: 0, buf };
                        return true;
                    }
                    return false;
                }
                if b == b'\\' {
                    self.lex = Lex::InKeyString { escape: true, unicode_rem: 0, buf };
                    return true;
                }
                if b == b'"' {
                    let Some(Frame::InObject { properties, seen, additional_properties, stage, key_buf, .. }) =
                        self.stack.last_mut()
                    else {
                        return false;
                    };
                    if !Self::key_prefix_allowed(properties, seen, *additional_properties, &buf, true) {
                        return false;
                    }
                    *key_buf = buf;
                    *stage = ObjStage::Colon;
                    self.lex = Lex::Ready;
                    return true;
                }
                if b < 0x20 {
                    return false;
                }
                buf.push(b as char);
                let Some(Frame::InObject { properties, seen, additional_properties, .. }) = self.stack.last() else {
                    return false;
                };
                if !Self::key_prefix_allowed(properties, seen, *additional_properties, &buf, false) {
                    return false;
                }
                self.lex = Lex::InKeyString { escape: false, unicode_rem: 0, buf };
                return true;
            }
            Lex::InString { escape, unicode_rem, mut buf, allowed } => {
                if unicode_rem > 0 {
                    if !b.is_ascii_hexdigit() {
                        return false;
                    }
                    buf.push(b as char);
                    self.lex = Lex::InString { escape: false, unicode_rem: unicode_rem - 1, buf, allowed };
                    return true;
                }
                if escape {
                    if b == b'u' {
                        self.lex = Lex::InString { escape: false, unicode_rem: 4, buf, allowed };
                        return true;
                    }
                    if let Some(decoded) = match b {
                        b'"' => Some('"'),
                        b'\\' => Some('\\'),
                        b'/' => Some('/'),
                        b'b' => Some('\x08'),
                        b'f' => Some('\x0c'),
                        b'n' => Some('\n'),
                        b'r' => Some('\r'),
                        b't' => Some('\t'),
                        _ => None,
                    } {
                        buf.push(decoded);
                        self.lex = Lex::InString { escape: false, unicode_rem: 0, buf, allowed };
                        return true;
                    }
                    return false;
                }
                if b == b'\\' {
                    self.lex = Lex::InString { escape: true, unicode_rem: 0, buf, allowed };
                    return true;
                }
                if b == b'"' {
                    if let Some(ref opts) = allowed
                        && !opts.iter().any(|o| o == &buf)
                    {
                        return false;
                    }
                    self.finish_value();
                    return true;
                }
                if b < 0x20 {
                    return false;
                }
                buf.push(b as char);
                if let Some(ref opts) = allowed
                    && !opts.iter().any(|o| o.starts_with(&buf))
                {
                    return false;
                }
                self.lex = Lex::InString { escape: false, unicode_rem: 0, buf, allowed };
                return true;
            }
            Lex::InLiteral { target, pos } => {
                if pos < target.len() && b == target[pos] {
                    if pos + 1 == target.len() {
                        self.finish_value();
                    } else {
                        self.lex = Lex::InLiteral { target, pos: pos + 1 };
                    }
                    return true;
                }
                return false;
            }
            Lex::InNumber { integer_only, has_dot, has_exp, need_digit, mut buf, allowed } => {
                if b.is_ascii_digit() {
                    buf.push(b as char);
                    if let Some(ref opts) = allowed
                        && !opts.iter().any(|o| o.starts_with(&buf))
                    {
                        return false;
                    }
                    self.lex = Lex::InNumber { integer_only, has_dot, has_exp, need_digit: false, buf, allowed };
                    return true;
                }
                if !integer_only && !need_digit && !has_dot && !has_exp && b == b'.' {
                    buf.push('.');
                    self.lex = Lex::InNumber { integer_only, has_dot: true, has_exp, need_digit: true, buf, allowed };
                    return true;
                }
                if !integer_only && !need_digit && !has_exp && (b == b'e' || b == b'E') {
                    buf.push(b as char);
                    self.lex = Lex::InNumber { integer_only, has_dot, has_exp: true, need_digit: true, buf, allowed };
                    return true;
                }
                if !integer_only && need_digit && has_exp && (b == b'+' || b == b'-') {
                    buf.push(b as char);
                    self.lex = Lex::InNumber { integer_only, has_dot, has_exp, need_digit: true, buf, allowed };
                    return true;
                }
                if need_digit {
                    return false;
                }
                if let Some(ref opts) = allowed
                    && !opts.iter().any(|o| o == &buf)
                {
                    return false;
                }
                self.finish_value();
                // Fall through to re-process delimiter byte `b`.
            }
            Lex::Ready => {}
        }

        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            return true;
        }
        if matches!(self.lex, Lex::Done) {
            return false;
        }

        let Some(top) = self.stack.pop() else {
            return false;
        };
        match top {
            Frame::ExpectValue(node) => self.start_schema_value(node, b),
            Frame::InObject { properties, required, additional_properties, mut seen, stage, key_buf } => {
                match stage {
                    ObjStage::KeyOrEnd => {
                        if b == b'}' {
                            if !required.is_subset(&seen) {
                                return false;
                            }
                            self.finish_value();
                            true
                        } else if b == b'"' {
                            let has_more = additional_properties
                                || properties.keys().any(|k| !seen.contains(k));
                            if !has_more {
                                return false;
                            }
                            self.stack.push(Frame::InObject {
                                properties, required, additional_properties, seen, stage: ObjStage::Key, key_buf,
                            });
                            self.lex = Lex::InKeyString { escape: false, unicode_rem: 0, buf: String::new() };
                            true
                        } else {
                            false
                        }
                    }
                    ObjStage::Key => {
                        if b == b'"' {
                            self.stack.push(Frame::InObject {
                                properties, required, additional_properties, seen, stage: ObjStage::Key, key_buf,
                            });
                            self.lex = Lex::InKeyString { escape: false, unicode_rem: 0, buf: String::new() };
                            true
                        } else {
                            false
                        }
                    }
                    ObjStage::Colon => {
                        if b == b':' {
                            let val_schema = properties.get(&key_buf).cloned().unwrap_or(SchemaNode::Any);
                            seen.insert(key_buf);
                            self.stack.push(Frame::InObject {
                                properties,
                                required,
                                additional_properties,
                                seen,
                                stage: ObjStage::CommaOrEnd,
                                key_buf: String::new(),
                            });
                            self.stack.push(Frame::ExpectValue(val_schema));
                            true
                        } else {
                            false
                        }
                    }
                    ObjStage::CommaOrEnd => {
                        if b == b',' {
                            let has_more = additional_properties
                                || properties.keys().any(|k| !seen.contains(k));
                            if !has_more {
                                return false;
                            }
                            self.stack.push(Frame::InObject {
                                properties, required, additional_properties, seen, stage: ObjStage::Key, key_buf,
                            });
                            true
                        } else if b == b'}' {
                            if !required.is_subset(&seen) {
                                return false;
                            }
                            self.finish_value();
                            true
                        } else {
                            false
                        }
                    }
                }
            }
            Frame::InArray { items, stage } => match stage {
                ArrStage::ValueOrEnd => {
                    if b == b']' {
                        self.finish_value();
                        true
                    } else {
                        let elem = items.clone();
                        self.stack.push(Frame::InArray { items, stage: ArrStage::CommaOrEnd });
                        self.start_schema_value(elem, b)
                    }
                }
                ArrStage::Value => {
                    let elem = items.clone();
                    self.stack.push(Frame::InArray { items, stage: ArrStage::CommaOrEnd });
                    self.start_schema_value(elem, b)
                }
                ArrStage::CommaOrEnd => {
                    if b == b',' {
                        self.stack.push(Frame::InArray { items, stage: ArrStage::Value });
                        true
                    } else if b == b']' {
                        self.finish_value();
                        true
                    } else {
                        false
                    }
                }
            },
            Frame::InAny(_) => unreachable!(),
        }
    }

    fn start_schema_value(&mut self, node: SchemaNode, b: u8) -> bool {
        match node {
            SchemaNode::Any => {
                let mut sub = JsonGrammarState::new();
                if !sub.step_byte(b) {
                    return false;
                }
                if sub.is_complete() {
                    self.finish_value();
                } else {
                    self.stack.push(Frame::InAny(sub));
                }
                true
            }
            SchemaNode::Null => {
                if b == b'n' {
                    self.lex = Lex::InLiteral { target: b"null", pos: 1 };
                    true
                } else {
                    false
                }
            }
            SchemaNode::Boolean { allowed } => {
                let ok_t = allowed.as_ref().is_none_or(|a| a.contains(&true));
                let ok_f = allowed.as_ref().is_none_or(|a| a.contains(&false));
                if b == b't' && ok_t {
                    self.lex = Lex::InLiteral { target: b"true", pos: 1 };
                    true
                } else if b == b'f' && ok_f {
                    self.lex = Lex::InLiteral { target: b"false", pos: 1 };
                    true
                } else {
                    false
                }
            }
            SchemaNode::Integer { allowed } => {
                let ok_char = b == b'-' || b.is_ascii_digit();
                if !ok_char {
                    return false;
                }
                let buf = (b as char).to_string();
                if let Some(ref opts) = allowed
                    && !opts.iter().any(|o| o.starts_with(&buf))
                {
                    return false;
                }
                self.lex = Lex::InNumber {
                    integer_only: true,
                    has_dot: false,
                    has_exp: false,
                    need_digit: b == b'-',
                    buf,
                    allowed,
                };
                true
            }
            SchemaNode::Number { allowed } => {
                if b != b'-' && !b.is_ascii_digit() {
                    return false;
                }
                let buf = (b as char).to_string();
                if let Some(ref opts) = allowed
                    && !opts.iter().any(|o| o.starts_with(&buf))
                {
                    return false;
                }
                self.lex = Lex::InNumber {
                    integer_only: false,
                    has_dot: false,
                    has_exp: false,
                    need_digit: b == b'-',
                    buf,
                    allowed,
                };
                true
            }
            SchemaNode::String { allowed } => {
                if b == b'"' {
                    self.lex = Lex::InString {
                        escape: false,
                        unicode_rem: 0,
                        buf: String::new(),
                        allowed,
                    };
                    true
                } else {
                    false
                }
            }
            SchemaNode::Array { items } => {
                if b == b'[' {
                    self.stack.push(Frame::InArray { items: *items, stage: ArrStage::ValueOrEnd });
                    true
                } else {
                    false
                }
            }
            SchemaNode::Object { properties, required, additional_properties } => {
                if b == b'{' {
                    self.stack.push(Frame::InObject {
                        properties,
                        required,
                        additional_properties,
                        seen: BTreeSet::new(),
                        stage: ObjStage::KeyOrEnd,
                        key_buf: String::new(),
                    });
                    true
                } else {
                    false
                }
            }
        }
    }

    pub fn can_advance(&self, text: &str) -> bool {
        let mut probe = self.clone();
        for b in text.bytes() {
            if !probe.step_byte(b) {
                return false;
            }
        }
        true
    }

    pub fn feed_str(&mut self, text: &str) -> bool {
        for b in text.bytes() {
            if !self.step_byte(b) {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_schema() -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "status": { "type": "string", "enum": ["ok", "error"] },
                "count": { "type": "integer" },
                "tags": { "type": "array", "items": { "type": "string" } }
            },
            "required": ["status", "count"],
            "additionalProperties": false
        })
    }

    #[test]
    fn schema_accepts_valid_and_enforces_required_and_types() {
        let mut g = JsonSchemaGrammarState::from_schema(&sample_schema()).unwrap();
        assert!(g.feed_str(r#"{"status":"ok","count":42,"tags":["a","b"]}"#));
        assert!(g.is_complete());
    }

    #[test]
    fn schema_rejects_unknown_key_wrong_type_bad_enum_and_missing_required() {
        let g = JsonSchemaGrammarState::from_schema(&sample_schema()).unwrap();
        // Unknown key rejected
        assert!(!g.can_advance(r#"{"unknown":1}"#));
        // Wrong enum value rejected
        assert!(!g.can_advance(r#"{"status":"maybe""#));
        // Float rejected for integer field
        assert!(!g.can_advance(r#"{"status":"ok","count":3.14}"#));
        // Missing required key `count` cannot close object
        assert!(!g.can_advance(r#"{"status":"ok"}"#));
        // Wrong array element type rejected
        assert!(!g.can_advance(r#"{"status":"ok","count":1,"tags":[123]}"#));
    }

    #[test]
    fn schema_handles_root_integer_refs_nested_arrays_and_additional_properties() {
        // Root-level integer completes without trailing whitespace
        let int_schema = serde_json::json!({"type": "integer"});
        let mut gi = JsonSchemaGrammarState::from_schema(&int_schema).unwrap();
        assert!(gi.feed_str("-128"));
        assert!(gi.is_complete());
        assert!(!gi.can_advance(".5"));

        // Nested $defs/$ref inside array + additionalProperties: true
        let nested = serde_json::json!({
            "$defs": {
                "Item": {
                    "type": "object",
                    "properties": {
                        "id": { "type": "integer" },
                        "active": { "type": "boolean" }
                    },
                    "required": ["id", "active"],
                    "additionalProperties": false
                }
            },
            "type": "object",
            "properties": {
                "items": { "type": "array", "items": { "$ref": "#/$defs/Item" } }
            },
            "required": ["items"],
            "additionalProperties": true
        });
        let mut gn = JsonSchemaGrammarState::from_schema(&nested).unwrap();
        assert!(gn.feed_str(r#"{"items":[{"id":1,"active":true}],"extra_note":"allowed"}"#));
        assert!(gn.is_complete());
        let gn0 = JsonSchemaGrammarState::from_schema(&nested).unwrap();
        assert!(!gn0.can_advance(r#"{"items":[{"id":1,"active":true,"bad":0}]}"#));
    }
}

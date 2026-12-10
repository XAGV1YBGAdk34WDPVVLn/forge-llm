//! Modular constrained-decoding grammar engines:
//! - [`JsonGrammarState`] — RFC 8259 JSON syntax (`response_format: {"type": "json_object"}`)
//! - [`JsonSchemaGrammarState`] — Strict JSON Schema field/type/required/enum enforcement
//!   (`response_format: {"type": "json_schema", "json_schema": {"schema": {...}}}`)
//! - [`GbnfGrammarState`] — Lightweight GBNF rule subset (`grammar: "root ::= ..."`)

pub mod gbnf;
pub mod json;
pub mod schema;

pub use gbnf::GbnfGrammarState;
pub use json::JsonGrammarState;
pub use schema::JsonSchemaGrammarState;

use nk_tokenizer::Tokenizer;

/// High-level grammar constraint attached to [`crate::SamplerConfig`].
#[derive(Debug, Clone, PartialEq)]
pub enum GrammarConstraint {
    /// Any valid RFC 8259 JSON value.
    Json,
    /// Strict JSON Schema object (`type`, `properties`, `required`, `additionalProperties`, `enum`, `const`, `items`, `$defs`).
    JsonSchema(serde_json::Value),
    /// llama.cpp-style GBNF grammar string (must define `root ::= ...`).
    Gbnf(String),
}

/// Active incremental grammar state during token decoding.
#[derive(Debug, Clone)]
pub enum GrammarState {
    Json(JsonGrammarState),
    Schema(JsonSchemaGrammarState),
    Gbnf(GbnfGrammarState),
}

impl GrammarState {
    /// Compile a [`GrammarConstraint`] into an incremental byte-level state machine.
    /// Falls back to [`JsonGrammarState`] only if an invalid schema/GBNF is passed by the caller;
    /// use [`Self::try_from_constraint`] when strict error reporting is desired.
    pub fn try_from_constraint(c: &GrammarConstraint) -> Result<Self, String> {
        match c {
            GrammarConstraint::Json => Ok(Self::Json(JsonGrammarState::new())),
            GrammarConstraint::JsonSchema(val) => {
                Ok(Self::Schema(JsonSchemaGrammarState::from_schema(val)?))
            }
            GrammarConstraint::Gbnf(src) => Ok(Self::Gbnf(GbnfGrammarState::parse(src)?)),
        }
    }

    pub fn is_complete(&self) -> bool {
        match self {
            Self::Json(g) => g.is_complete(),
            Self::Schema(g) => g.is_complete(),
            Self::Gbnf(g) => g.is_complete(),
        }
    }

    pub fn can_advance(&self, text: &str) -> bool {
        match self {
            Self::Json(g) => g.can_advance(text),
            Self::Schema(g) => g.can_advance(text),
            Self::Gbnf(g) => g.can_advance(text),
        }
    }

    pub fn feed_str(&mut self, text: &str) -> bool {
        match self {
            Self::Json(g) => g.feed_str(text),
            Self::Schema(g) => g.feed_str(text),
            Self::Gbnf(g) => g.feed_str(text),
        }
    }

    /// Mask all disallowed tokens to `-inf` in `logits` (keeping at least 1 legal token if any exist).
    pub fn mask_logits(&self, tokenizer: &Tokenizer, logits: &mut [f32]) {
        let mut allowed_any = false;
        let complete = self.is_complete();
        for (id, logit) in logits.iter_mut().enumerate() {
            let tid = id as u32;
            if tokenizer.is_stop_token(tid) {
                if complete {
                    allowed_any = true;
                } else {
                    *logit = f32::NEG_INFINITY;
                }
                continue;
            }
            if complete {
                *logit = f32::NEG_INFINITY;
                continue;
            }
            let piece = tokenizer.decode_token(tid);
            if !piece.is_empty() && self.can_advance(&piece) {
                allowed_any = true;
            } else {
                *logit = f32::NEG_INFINITY;
            }
        }
        if !allowed_any
            && let Some(slot) = logits.get_mut(tokenizer.eos_id as usize)
        {
            *slot = 0.0;
        }
    }
}

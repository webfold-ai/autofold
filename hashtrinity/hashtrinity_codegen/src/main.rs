//! Offline codegen: read a `.rs` file, tokenize it with `hashtrinity`'s own `proc_masq::tokenize`
//! (no `proc-macro2` dependency), find every `#[derive(...)]`'d struct/enum whose derive list
//! includes one hashtrinity_derive already knows how to generate (`Term`/`ToSchema`/`Validate`/
//! `IntoParams`/`Collapse`) and every `#[hashtrinity::openapi::path(...)]`-tagged function, and
//! call the EXACT SAME codegen logic `hashtrinity_derive`'s proc-macros use (shared via `#[path]`
//! below — `hashtrinity_derive` is `proc-macro = true` and can't export it as a library, so this
//! is the only way to reuse it outside an actual macro invocation).
//!
//! Prints one block per match to stdout, in a simple format a driver script parses to edit the
//! source file: strip the matched derive names from the original attribute (everything else,
//! including doc comments and non-hashtrinity derives, stays untouched — this tool never rewrites
//! the struct/enum definition itself, only tokenizes it to understand its shape), then insert the
//! generated `impl` blocks after the item. That's what turns a per-compile proc-macro expansion
//! into a one-time, checked-in source generation step (`sang emit`'s "write the closed form,
//! don't re-run the loop" move, applied to derive macros instead of a runtime loop).

// `derive_struct`'s (Collapse) generated `impl` block is the single largest `quote_tokens!`
// template shared via `codegen.rs` — same recursion-limit bump `hashtrinity_derive` itself needs.
#![recursion_limit = "512"]
// `codegen.rs` is shared whole (matching how `hashtrinity_derive` itself shares it); this tool
// only calls a subset (Error's derive_error_enum/struct aren't wired up here yet).
#![allow(dead_code)]

#[macro_use]
#[path = "../../src/proc_masq.rs"]
mod proc_masq;

#[path = "../../hashtrinity_derive/src/codegen.rs"]
mod codegen;

use proc_masq::{Data, DeriveInput, Fields, FromTokens, Ident, TokenStream, TokenTree};
use std::env;
use std::fs;

/// The hashtrinity-known derive macro names this tool can generate code for — matched against
/// the LAST segment of a (possibly path-qualified) entry in a `#[derive(...)]` list, so both
/// `#[derive(Term)]` and `#[derive(hashtrinity::Term)]` match.
const KNOWN_DERIVES: &[&str] = &["Term", "ToSchema", "Validate", "IntoParams", "Collapse"];

fn last_segment(path_tokens: &[&TokenTree]) -> Option<String> {
    for tt in path_tokens.iter().rev() {
        if let TokenTree::Ident(id) = tt {
            return Some(id.sym.clone());
        }
    }
    None
}

/// Split a `derive(...)` group's inner tokens on top-level commas, returning each entry's own
/// token slice (so `hashtrinity::Term` stays one entry, not three).
fn split_derive_entries(inner: &TokenStream) -> Vec<Vec<&TokenTree>> {
    let mut entries = vec![Vec::new()];
    for tt in inner.iter() {
        match tt {
            TokenTree::Punct(p) if p.ch == ',' => entries.push(Vec::new()),
            _ => entries.last_mut().unwrap().push(tt),
        }
    }
    entries.into_iter().filter(|e| !e.is_empty()).collect()
}

/// One matched item: its name, which known derives it requested, and the tokens of its OWN
/// definition (attributes stripped) — enough to parse as a `DeriveInput` and run codegen.
struct Matched {
    name: String,
    derives: Vec<String>,
    item_tokens: TokenStream,
}

/// One matched `#[hashtrinity::openapi::path(...)]`-tagged function.
struct MatchedPath {
    fn_name: String,
    attr_tokens: TokenStream,
}

/// Does this attribute group's content look like `derive(...)`? Returns the derive group's inner
/// tokens if so.
fn as_derive_group(attr_inner: &TokenStream) -> Option<TokenStream> {
    let toks: Vec<&TokenTree> = attr_inner.iter().collect();
    let TokenTree::Ident(id) = toks.first()? else { return None };
    if id.sym != "derive" {
        return None;
    }
    let TokenTree::Group(g) = toks.get(1)? else { return None };
    Some(g.stream.clone())
}

/// Does this attribute group's content look like `hashtrinity::openapi::path(...)` or a bare
/// `path(...)` (post `use hashtrinity::openapi::path;`)? Returns the path attribute's own inner
/// tokens (the `(...)` args) if so.
fn as_openapi_path_attr(attr_inner: &TokenStream) -> Option<TokenStream> {
    let toks: Vec<&TokenTree> = attr_inner.iter().collect();
    let last_ident_before_group = toks.iter().enumerate().find_map(|(i, tt)| match tt {
        TokenTree::Group(g) if matches!(g.delimiter, proc_masq::Delimiter::Parenthesis) => {
            if i == 0 {
                return None;
            }
            match toks[i - 1] {
                TokenTree::Ident(id) if id.sym == "path" => Some(g.stream.clone()),
                _ => None,
            }
        }
        _ => None,
    });
    last_ident_before_group
}

/// Walk the top-level token stream, grouping consecutive `#[...]` attributes with the item they
/// annotate, and collecting every derive-matched struct/enum plus every path-tagged function.
fn scan(ts: &TokenStream) -> (Vec<Matched>, Vec<MatchedPath>) {
    let all: Vec<&TokenTree> = ts.iter().collect();
    let mut matched = Vec::new();
    let mut matched_paths = Vec::new();
    let mut i = 0;
    while i < all.len() {
        // collect a run of attributes starting here
        let mut derive_names: Vec<String> = Vec::new();
        let mut path_attr_tokens: Option<TokenStream> = None;
        let attrs_start = i;
        while i + 1 < all.len() {
            let TokenTree::Punct(p) = all[i] else { break };
            if p.ch != '#' {
                break;
            }
            let TokenTree::Group(g) = all[i + 1] else { break };
            if !matches!(g.delimiter, proc_masq::Delimiter::Bracket) {
                break;
            }
            if let Some(derive_inner) = as_derive_group(&g.stream) {
                for entry in split_derive_entries(&derive_inner) {
                    if let Some(name) = last_segment(&entry) {
                        if KNOWN_DERIVES.contains(&name.as_str()) {
                            derive_names.push(name);
                        }
                    }
                }
            } else if let Some(p) = as_openapi_path_attr(&g.stream) {
                path_attr_tokens = Some(p);
            }
            i += 2;
        }
        let _ = attrs_start;

        if i >= all.len() {
            break;
        }

        // does this item look like `pub? struct Name` / `pub? enum Name` / `pub? fn name`?
        let mut j = i;
        if let TokenTree::Ident(id) = all[j] {
            if id.sym == "pub" {
                j += 1;
                // pub(crate)/pub(super) etc.
                if let Some(TokenTree::Group(_)) = all.get(j) {
                    j += 1;
                }
            }
        }
        match all.get(j) {
            Some(TokenTree::Ident(kw)) if kw.sym == "struct" || kw.sym == "enum" => {
                let Some(TokenTree::Ident(name_id)) = all.get(j + 1) else {
                    i = j + 1;
                    continue;
                };
                if !derive_names.is_empty() {
                    // the item's own tokens: from the struct/enum keyword to the end of its body
                    // (a Group for struct-with-fields/enum, or up to `;` for a unit/tuple struct).
                    let item_start = j;
                    let mut k = j;
                    let mut item_tokens = TokenStream::new();
                    // walk forward collecting tokens until we've consumed the defining Group
                    // (or a `;` for a semicolon-terminated struct).
                    let mut saw_group = false;
                    while k < all.len() {
                        match all[k] {
                            TokenTree::Group(g) if matches!(g.delimiter, proc_masq::Delimiter::Brace) => {
                                item_tokens.push(all[k].clone());
                                saw_group = true;
                                k += 1;
                                break;
                            }
                            TokenTree::Punct(p) if p.ch == ';' => {
                                item_tokens.push(all[k].clone());
                                saw_group = true;
                                k += 1;
                                break;
                            }
                            _ => {
                                item_tokens.push(all[k].clone());
                                k += 1;
                            }
                        }
                    }
                    let _ = item_start;
                    if saw_group {
                        matched.push(Matched { name: name_id.sym.clone(), derives: derive_names, item_tokens });
                    }
                    i = k;
                    continue;
                }
                i = j + 1;
            }
            Some(TokenTree::Ident(kw)) if kw.sym == "fn" => {
                if let (Some(path_toks), Some(TokenTree::Ident(name_id))) = (path_attr_tokens, all.get(j + 1)) {
                    matched_paths.push(MatchedPath { fn_name: name_id.sym.clone(), attr_tokens: path_toks });
                }
                i = j + 1;
            }
            _ => {
                i = j.max(i + 1);
            }
        }
    }
    (matched, matched_paths)
}

fn parse_derive_input(item_tokens: &TokenStream) -> Result<DeriveInput, String> {
    let mut cursor = item_tokens.cursor();
    DeriveInput::from_tokens(&mut cursor).map_err(|e| e.to_string())
}

fn generate_for(name: &Ident, data: &Data, derive: &str) -> Result<TokenStream, String> {
    match (derive, data) {
        ("Term", Data::Struct(Fields::Named(fields))) => Ok(codegen::derive_term_struct(name, fields)),
        ("Term", Data::Enum(variants)) => Ok(codegen::derive_term_enum(name, variants)),
        ("ToSchema", Data::Struct(Fields::Named(fields))) => Ok(codegen::derive_to_schema_struct(name, fields)),
        ("ToSchema", Data::Enum(variants)) => Ok(codegen::derive_to_schema_enum(name, variants)),
        ("Validate", Data::Struct(Fields::Named(fields))) => Ok(codegen::derive_validate_struct(name, fields)),
        ("IntoParams", Data::Struct(Fields::Named(fields))) => Ok(codegen::derive_into_params_struct(name, fields)),
        ("Collapse", Data::Struct(Fields::Named(fields))) => Ok(codegen::derive_struct(name, fields)),
        ("Collapse", Data::Enum(variants)) => Ok(codegen::derive_enum(name, variants)),
        _ => Err(format!("{derive}: unsupported shape for {}", name.sym)),
    }
}

fn main() {
    let path = env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: hashtrinity-codegen <file.rs>");
        std::process::exit(2);
    });
    let src = fs::read_to_string(&path).unwrap_or_else(|e| {
        eprintln!("failed to read {path}: {e}");
        std::process::exit(1);
    });
    let ts = proc_masq::tokenize(&src).unwrap_or_else(|e| {
        eprintln!("tokenize error in {path}: {e}");
        std::process::exit(1);
    });
    let (matched, matched_paths) = scan(&ts);

    for m in &matched {
        let di = match parse_derive_input(&m.item_tokens) {
            Ok(di) => di,
            Err(e) => {
                eprintln!("=== SKIP {} ({}): parse error: {} ===", m.name, m.derives.join(","), e);
                continue;
            }
        };
        let mut rendered_impls = String::new();
        let mut used_derives = Vec::new();
        for d in &m.derives {
            match generate_for(&di.ident, &di.data, d) {
                Ok(toks) => {
                    rendered_impls.push_str(&proc_masq::render(&toks));
                    rendered_impls.push_str("\n\n");
                    used_derives.push(d.clone());
                }
                Err(e) => eprintln!("=== SKIP {} derive {}: {} ===", m.name, d, e),
            }
        }
        if used_derives.is_empty() {
            continue;
        }
        println!("===TYPE:{}===", m.name);
        println!("DERIVES:{}", used_derives.join(","));
        println!("---GENERATED---");
        println!("{rendered_impls}");
        println!("===END===");
    }

    for mp in &matched_paths {
        let body = codegen::parse_path_attr(&mp.attr_tokens);
        let fn_name = Ident::new(&format!("__path_{}", mp.fn_name), proc_masq::Span::call_site());
        let full: TokenStream = quote_tokens! {
            #[allow(non_snake_case)]
            pub fn #fn_name() -> (&'static str, &'static str, ::hashtrinity::codec::syntax::SyntaxTerm) {
                #body
            }
        };
        println!("===PATHFN:{}===", mp.fn_name);
        println!("---GENERATED---");
        println!("{}", proc_masq::render(&full));
        println!("===END===");
    }
}

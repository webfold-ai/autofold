# Third-party dependency licences

This table lists every package in the committed `Cargo.lock` (39 packages: the 1 workspace crate and 38 dependencies), with the licence each package declares in its `Cargo.toml` and where it comes from.

Produced on the build box (cargo 1.97.0) from the committed lockfile with:

```sh
cargo tree --locked --workspace --all-features --target all -e normal,build,dev --prefix none --format '{p}|{l}'
```

`--locked` makes cargo fail if `Cargo.lock` and the manifests disagree, so the table and the lockfile cannot drift apart silently. To regenerate it, run the same command and compare.

Every dependency is available under MIT, Apache-2.0, Unlicense, CC0-1.0 or MIT-0 terms; there is no copyleft dependency.

| package | version | licence | source |
|---|---|---|---|
| aho-corasick | 1.1.5 | Unlicense OR MIT | crates.io |
| apeiron | 0.1.0 | Apache-2.0 | git: github.com/webfold-ai/apeiron @ b101b156 |
| apeiron | 0.1.0 | Apache-2.0 | git: github.com/webfold-ai/apeiron @ e8dab3e1 |
| arrayvec | 0.7.9 | MIT OR Apache-2.0 | crates.io |
| autofold | 0.1.0 | Apache-2.0 | this workspace |
| base64 | 0.22.1 | MIT OR Apache-2.0 | crates.io |
| blake3 | 1.8.8 | CC0-1.0 OR Apache-2.0 OR Apache-2.0 WITH LLVM-exception | crates.io |
| boost | 0.1.0 | Apache-2.0 | git: github.com/webfold-ai/boost @ 90fcae36 |
| cc | 1.12.0 | MIT OR Apache-2.0 | crates.io |
| cfg-if | 1.0.5 | MIT OR Apache-2.0 | crates.io |
| constant_time_eq | 0.6.2 | CC0-1.0 OR MIT-0 OR Apache-2.0 | crates.io |
| cpufeatures | 0.3.1 | MIT OR Apache-2.0 | crates.io |
| crossbeam-deque | 0.8.8 | MIT OR Apache-2.0 | crates.io |
| crossbeam-epoch | 0.9.21 | MIT OR Apache-2.0 | crates.io |
| crossbeam-utils | 0.8.23 | MIT OR Apache-2.0 | crates.io |
| either | 1.19.0 | MIT OR Apache-2.0 | crates.io |
| find-msvc-tools | 0.1.16 | MIT OR Apache-2.0 | crates.io |
| guardfold | 0.1.0 | Apache-2.0 | git: github.com/webfold-ai/guardfold @ 1c40b98f |
| itoa | 1.0.19 | MIT OR Apache-2.0 | crates.io |
| libc | 0.2.191 | MIT OR Apache-2.0 | crates.io |
| memchr | 2.8.3 | Unlicense OR MIT | crates.io |
| proc-macro2 | 1.0.107 | MIT OR Apache-2.0 | crates.io |
| quote | 1.0.47 | MIT OR Apache-2.0 | crates.io |
| rayon-core | 1.13.0 | MIT OR Apache-2.0 | crates.io |
| rayon | 1.12.0 | MIT OR Apache-2.0 | crates.io |
| regex-automata | 0.4.19 | MIT OR Apache-2.0 | crates.io |
| regex-syntax | 0.8.12 | MIT OR Apache-2.0 | crates.io |
| regex | 1.13.2 | MIT OR Apache-2.0 | crates.io |
| rustversion | 1.0.23 | MIT OR Apache-2.0 | crates.io |
| serde_core | 1.0.229 | MIT OR Apache-2.0 | crates.io |
| serde_derive | 1.0.229 | MIT OR Apache-2.0 | crates.io |
| serde_json | 1.0.154 | MIT OR Apache-2.0 | crates.io |
| serde | 1.0.229 | MIT OR Apache-2.0 | crates.io |
| shlex | 2.0.1 | MIT OR Apache-2.0 | crates.io |
| syn | 3.0.10 | MIT OR Apache-2.0 | crates.io |
| unicode-ident | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 | crates.io |
| wirefold_derive | 0.1.0 | Apache-2.0 | git: github.com/webfold-ai/wirefold @ fdbad94b |
| wirefold | 0.1.0 | Apache-2.0 | git: github.com/webfold-ai/wirefold @ fdbad94b |
| zmij | 1.0.23 | MIT | crates.io |

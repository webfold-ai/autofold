//! simt — the SIMT (GPU) substrate value: the 12-op trinity alphabet encoded to SPIR-V.
//!
//! The scalar substrates (x86-64 / ARM64 / RISC-V) are three *values* of one `Isa` structure —
//! the target is a data parameter, never a hand-split backend (song `src/Song/Metal.lean`,
//! sanguine `proof/Runtime/MetalNative.lean`). This module is the **fourth value**: the same
//! twelve ops (song `src/Song/ISA.lean`, `SimtIsa` — `encodeOp : Op → (tyId resId aId bId) →
//! List Nat`), lowered to SPIR-V words instead of instruction bytes. SSA ids replace registers;
//! everything else is the same shape: one op table, one module wrapper (the ELF-header analog),
//! one reference the emitted code must match ([`op_ref`], the `Prog.eval` analog).
//!
//! The compute alphabet is ONE trinity {throne, select, accum} — the same {B, NB, B/U} as the
//! table's merges — each face 3 core ops + 1 doorway. 3 × 4 = 12, closed.
//!
//! Every SPIR-V word below is cited to the local Khronos grammar
//! (`~/Workspace/SPIRV-Headers/include/spirv/unified1/spirv.core.grammar.json`, and
//! `extinst.glsl.std.450.grammar.json` for the throne extremum), never from memory. The modules
//! are SPIR-V 1.3 (`StorageBuffer` storage class, version 1.3 in the grammar) targeting
//! Vulkan 1.1+; gate with `spirv-val --target-env vulkan1.1` (`tests/simt.rs`) and run on the
//! metal with `examples/simt_check.rs`.
//!
//! Scope, honestly: the encoder, a one-invocation op check, and ONE kernel — the GEMV fold
//! ([`gemv_module`], licensed by sanguine `SplitReduce`/`FusionCost`/`MemoryLevelParallelism`,
//! sustained 895±5 GB/s fp32 on RTX 5080 vs cuBLAS's 902-911 at boost — parity within 1-2%,
//! both ≥93% of the 960 spec). The wave face (ballot/shuffle — sanguine `SimtSelect.movemask`,
//! proven), the four merges as atomics, and the nibble chart GEMV are named next rungs.
//!
//! **Builder families — the GPU primitive surface** (dispatched by [`crate::gpu::Gpu`], the
//! device-side parallel of the CPU `Table`). The public `_bytes` builders here are two families:
//! the *op alphabet* ([`spv_bytes`] — one of the 12 ops as a one-invocation kernel) and *GEMM*
//! ([`gemv_bytes`], [`gemv_dp4a_bytes`], [`gemv_dp4a_dyn_bytes`] — the quantized matmul, the
//! [`Carrier`] the dial, the crown jewel). The transformer glue (norm/rotor/gate/attention)
//! lives one module over in [`crate::simt_nn`]; both are `#[cfg]`-free (always built) — only the
//! runtime that dispatches them is behind the `gpu` feature.

/// The three compute faces — the trinity, same as the table's merges.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OpFace {
    /// B — extremum / unit / compare: the throne face (the set/max merge on the metal).
    Throne,
    /// NB — the bit ops: the select face (the keep/bit merge on the metal).
    Select,
    /// B/U — arithmetic / place: the accum face (the count merge on the metal).
    Accum,
}

/// The 12 metal ops: each face's sub-trinity (3 core + 1 doorway). Mirrors song
/// `src/Song/ISA.lean` `Op` exactly — same names, same split, same doorways.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Op {
    /// throne: max (the B merge).
    TMax,
    /// throne: min.
    TMin,
    /// throne: unit — the deliberate no-op (result = first operand, no instruction).
    TUnit,
    /// throne doorway: signed less-than predicate (1 / 0).
    TCmp,
    /// select: xor.
    SXor,
    /// select: and.
    SAnd,
    /// select: or.
    SOr,
    /// select doorway: complement (unary, on the first operand).
    SNot,
    /// accum: add (the count merge).
    AAdd,
    /// accum: mul.
    AMul,
    /// accum: signed division (truncated, like x86 `idiv` / RISC-V `DIV`).
    ADiv,
    /// accum doorway: shift left (place).
    AShift,
}

impl Op {
    /// All twelve, 4/4/4 across the faces — the closed compute alphabet.
    pub const ALL: [Op; 12] = [
        Op::TMax,
        Op::TMin,
        Op::TUnit,
        Op::TCmp,
        Op::SXor,
        Op::SAnd,
        Op::SOr,
        Op::SNot,
        Op::AAdd,
        Op::AMul,
        Op::ADiv,
        Op::AShift,
    ];

    /// Which face this op belongs to.
    pub const fn face(self) -> OpFace {
        match self {
            Op::TMax | Op::TMin | Op::TUnit | Op::TCmp => OpFace::Throne,
            Op::SXor | Op::SAnd | Op::SOr | Op::SNot => OpFace::Select,
            Op::AAdd | Op::AMul | Op::ADiv | Op::AShift => OpFace::Accum,
        }
    }

    /// The three doorways (compare / complement / place) — one per face.
    pub const fn is_doorway(self) -> bool {
        matches!(self, Op::TCmp | Op::SNot | Op::AShift)
    }

    /// A short stable name (test labels, artifact filenames).
    pub const fn name(self) -> &'static str {
        match self {
            Op::TMax => "tmax",
            Op::TMin => "tmin",
            Op::TUnit => "tunit",
            Op::TCmp => "tcmp",
            Op::SXor => "sxor",
            Op::SAnd => "sand",
            Op::SOr => "sor",
            Op::SNot => "snot",
            Op::AAdd => "aadd",
            Op::AMul => "amul",
            Op::ADiv => "adiv",
            Op::AShift => "ashift",
        }
    }
}

// ── The SPIR-V response set (spirv.core.grammar.json; version word = 1.3). ──────────────────────
// Instruction word 0 is (word_count << 16) | opcode; operands follow, one word each (strings are
// packed UTF-8, NUL-terminated, LE — "Physical Layout of a SPIR-V Module and Instruction").

// Core opcodes, cited from spirv.core.grammar.json (`"opname" : …, "opcode" : …`):
const OP_EXT_INST_IMPORT: u32 = 11; // OpExtInstImport (result, name)
const OP_EXT_INST: u32 = 12; //        OpExtInst (type, result, set, instruction, operands…)
const OP_MEMORY_MODEL: u32 = 14; //    OpMemoryModel (addressing, memory)
const OP_ENTRY_POINT: u32 = 15; //     OpEntryPoint (model, entry, name, interface…)
const OP_EXECUTION_MODE: u32 = 16; //  OpExecutionMode (entry, mode, literals…)
const OP_CAPABILITY: u32 = 17; //      OpCapability (capability)
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21; //        OpTypeInt (result, width, signedness)
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32; //    OpTypePointer (result, storage class, type)
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43; //        OpConstant (type, result, value)
const OP_FUNCTION: u32 = 54; //        OpFunction (type, result, control, fn type)
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59; //        OpVariable (type, result, storage class)
const OP_LOAD: u32 = 61; //            OpLoad (type, result, pointer)
const OP_STORE: u32 = 62; //           OpStore (pointer, object)
const OP_ACCESS_CHAIN: u32 = 65; //    OpAccessChain (type, result, base, indexes…)
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_IADD: u32 = 128;
const OP_IMUL: u32 = 132;
const OP_SDIV: u32 = 135;
const OP_SELECT: u32 = 169; //         OpSelect (type, result, cond, then, else)
const OP_SLESS_THAN: u32 = 177; //     OpSLessThan (bool type, result, a, b)
const OP_SHIFT_LEFT_LOGICAL: u32 = 196; // (type, result, base, shift)
const OP_BITWISE_OR: u32 = 197;
const OP_BITWISE_XOR: u32 = 198;
const OP_BITWISE_AND: u32 = 199;
const OP_NOT: u32 = 200;
const OP_LABEL: u32 = 248;
const OP_RETURN: u32 = 253;

// Enums, cited from spirv.core.grammar.json operand_kinds:
const CAP_SHADER: u32 = 1; //          Capability.Shader
const MODEL_GL_COMPUTE: u32 = 5; //    ExecutionModel.GLCompute
const ADDR_LOGICAL: u32 = 0; //        AddressingModel.Logical
const MEM_GLSL450: u32 = 1; //         MemoryModel.GLSL450
const MODE_LOCAL_SIZE: u32 = 17; //    ExecutionMode.LocalSize
const SC_STORAGE_BUFFER: u32 = 12; //  StorageClass.StorageBuffer (version 1.3)
const DEC_BLOCK: u32 = 2; //           Decoration.Block
const DEC_BINDING: u32 = 33; //        Decoration.Binding
const DEC_DESCRIPTOR_SET: u32 = 34; // Decoration.DescriptorSet
const DEC_OFFSET: u32 = 35; //         Decoration.Offset
// extinst.glsl.std.450.grammar.json: the throne extremum is the GLSL.std.450 extended set —
// core SPIR-V has no integer max/min instruction (grep the grammar), same as x86 needing
// cmp+cmov for `maxRR`.
const GLSL_UNPACK_HALF2X16: u32 = 62; // UnpackHalf2x16 (v) — the F16 carrier's decode
const GLSL_SMIN: u32 = 39; //          SMin (x, y)
const GLSL_SMAX: u32 = 42; //          SMax (x, y)

/// SPIR-V magic (spirv.core.grammar.json `"magic_number"`).
pub const SPV_MAGIC: u32 = 0x0723_0203;
/// Version word 1.3 (0 | major | minor | 0) — the floor for `StorageBuffer` without extensions.
pub const SPV_VERSION_1_3: u32 = 0x0001_0300;

// ── The fixed id layout of [`spv_module`] — the wrapper is ours, so the auxiliary ids the
//    doorway ops need (bool type, 0/1 constants, the ext-inst set, one scratch) are pinned data,
//    exactly like the scalar ISAs pinning rd=reg0/rs=reg1 for `shlV`/`setlt` (Metal.lean). ──────
/// %1 — OpExtInstImport "GLSL.std.450" (the throne extremum's set).
pub const ID_GLSL: u32 = 1;
const ID_VOID: u32 = 2;
const ID_FN_TY: u32 = 3;
/// %4 — OpTypeInt 32 1: the one carrier type (the paper's abstract model is per-thread 32-bit
/// scalar; signedness tags the type, the opcode carries the semantics).
pub const ID_INT: u32 = 4;
/// %5 — OpTypeBool (the compare doorway's intermediate).
pub const ID_BOOL: u32 = 5;
const ID_PTR_INT: u32 = 6;
const ID_STRUCT: u32 = 7;
const ID_PTR_STRUCT: u32 = 8;
const ID_VAR: u32 = 9;
/// %10 — int constant 0 (compare doorway's "else"; struct index of `a`).
pub const ID_C0: u32 = 10;
/// %11 — int constant 1 (compare doorway's "then"; struct index of `b`).
pub const ID_C1: u32 = 11;
const ID_C2: u32 = 12;
const ID_MAIN: u32 = 13;
const ID_ENTRY: u32 = 14;
const ID_AC_A: u32 = 15;
/// %16 — the loaded first operand `a`.
pub const ID_A: u32 = 16;
const ID_AC_B: u32 = 17;
/// %18 — the loaded second operand `b`.
pub const ID_B: u32 = 18;
/// %19 — the doorway scratch (TCmp's OpSLessThan bool result); free for single-instruction ops.
pub const ID_SCRATCH: u32 = 19;
/// %20 — the op result every body writes (TUnit writes none; its result IS `a`).
pub const ID_RES: u32 = 20;
const ID_AC_OUT: u32 = 21;
const ID_BOUND: u32 = 22;

/// **The SimtIsa encoder** — song `ISA.lean`'s `SimtIsa.encodeOp : Op → (tyId resId aId bId) →
/// List Nat`, filled in. One op → its SPIR-V words, SSA form (`res = op a b` over type `ty`).
///
/// The three doorways lean on the wrapper's pinned ids, exactly as the scalar encoders pin
/// registers: `TCmp` is OpSLessThan (into [`ID_SCRATCH`], type [`ID_BOOL`]) then OpSelect
/// 1/0 ([`ID_C1`]/[`ID_C0`]) — the SPIR-V `setlt` sequence; `TMax`/`TMin` are OpExtInst
/// GLSL.std.450 SMax/SMin via [`ID_GLSL`]; `TUnit` is the deliberate no-op (empty, result = `a`),
/// same as `toIns`'s `[]`.
pub fn encode_op(op: Op, ty: u32, res: u32, a: u32, b: u32) -> Vec<u32> {
    let bin = |opc: u32| vec![(5 << 16) | opc, ty, res, a, b];
    match op {
        Op::AAdd => bin(OP_IADD),
        Op::AMul => bin(OP_IMUL),
        Op::ADiv => bin(OP_SDIV),
        Op::AShift => bin(OP_SHIFT_LEFT_LOGICAL),
        Op::SXor => bin(OP_BITWISE_XOR),
        Op::SAnd => bin(OP_BITWISE_AND),
        Op::SOr => bin(OP_BITWISE_OR),
        Op::SNot => vec![(4 << 16) | OP_NOT, ty, res, a],
        Op::TMax => vec![(7 << 16) | OP_EXT_INST, ty, res, ID_GLSL, GLSL_SMAX, a, b],
        Op::TMin => vec![(7 << 16) | OP_EXT_INST, ty, res, ID_GLSL, GLSL_SMIN, a, b],
        Op::TCmp => vec![
            (5 << 16) | OP_SLESS_THAN,
            ID_BOOL,
            ID_SCRATCH,
            a,
            b,
            (6 << 16) | OP_SELECT,
            ty,
            res,
            ID_SCRATCH,
            ID_C1,
            ID_C0,
        ],
        Op::TUnit => vec![],
    }
}

/// A NUL-terminated LE-packed literal string, padded to the word (the SPIR-V string encoding).
fn lit_string(s: &str) -> Vec<u32> {
    let mut bytes: Vec<u8> = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// **The module wrapper — the ELF-header analog** (`Metal.elfReducerM` for the SIMT face): wrap
/// one op body in a complete SPIR-V 1.3 compute module. One SSBO (set 0, binding 0) of three
/// ints `{a, b, out}` at offsets 0/4/8; entry `main`, LocalSize 1·1·1 — ONE invocation, the
/// scalar check (the wave face is the next rung, deliberately not here). Loads `a`,`b`, runs the
/// op ([`encode_op`] at the pinned ids), stores the result.
pub fn spv_module(op: Op) -> Vec<u32> {
    let mut w = vec![SPV_MAGIC, SPV_VERSION_1_3, 0, ID_BOUND, 0];
    // capabilities / imports / memory model / entry (the spec's logical-layout order)
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
    let glsl = lit_string("GLSL.std.450"); // 4 words
    w.push(((2 + glsl.len() as u32) << 16) | OP_EXT_INST_IMPORT);
    w.push(ID_GLSL);
    w.extend(&glsl);
    w.extend([(3 << 16) | OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450]);
    let main = lit_string("main"); // 2 words
    w.push(((3 + main.len() as u32) << 16) | OP_ENTRY_POINT);
    w.extend([MODEL_GL_COMPUTE, ID_MAIN]);
    w.extend(&main);
    w.extend([(6 << 16) | OP_EXECUTION_MODE, ID_MAIN, MODE_LOCAL_SIZE, 1, 1, 1]);
    // decorations: the SSBO block {int,int,int} @ 0/4/8, set 0 binding 0
    w.extend([(3 << 16) | OP_DECORATE, ID_STRUCT, DEC_BLOCK]);
    for (member, off) in [(0u32, 0u32), (1, 4), (2, 8)] {
        w.extend([(5 << 16) | OP_MEMBER_DECORATE, ID_STRUCT, member, DEC_OFFSET, off]);
    }
    w.extend([(4 << 16) | OP_DECORATE, ID_VAR, DEC_DESCRIPTOR_SET, 0]);
    w.extend([(4 << 16) | OP_DECORATE, ID_VAR, DEC_BINDING, 0]);
    // types / constants / the variable
    w.extend([(2 << 16) | OP_TYPE_VOID, ID_VOID]);
    w.extend([(3 << 16) | OP_TYPE_FUNCTION, ID_FN_TY, ID_VOID]);
    w.extend([(4 << 16) | OP_TYPE_INT, ID_INT, 32, 1]);
    w.extend([(2 << 16) | OP_TYPE_BOOL, ID_BOOL]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, ID_PTR_INT, SC_STORAGE_BUFFER, ID_INT]);
    w.extend([(5 << 16) | OP_TYPE_STRUCT, ID_STRUCT, ID_INT, ID_INT, ID_INT]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, ID_PTR_STRUCT, SC_STORAGE_BUFFER, ID_STRUCT]);
    w.extend([(4 << 16) | OP_VARIABLE, ID_PTR_STRUCT, ID_VAR, SC_STORAGE_BUFFER]);
    for (id, v) in [(ID_C0, 0u32), (ID_C1, 1), (ID_C2, 2)] {
        w.extend([(4 << 16) | OP_CONSTANT, ID_INT, id, v]);
    }
    // main: load a, load b, the op body, store out
    w.extend([(5 << 16) | OP_FUNCTION, ID_VOID, ID_MAIN, 0, ID_FN_TY]);
    w.extend([(2 << 16) | OP_LABEL, ID_ENTRY]);
    w.extend([(5 << 16) | OP_ACCESS_CHAIN, ID_PTR_INT, ID_AC_A, ID_VAR, ID_C0]);
    w.extend([(4 << 16) | OP_LOAD, ID_INT, ID_A, ID_AC_A]);
    w.extend([(5 << 16) | OP_ACCESS_CHAIN, ID_PTR_INT, ID_AC_B, ID_VAR, ID_C1]);
    w.extend([(4 << 16) | OP_LOAD, ID_INT, ID_B, ID_AC_B]);
    w.extend(encode_op(op, ID_INT, ID_RES, ID_A, ID_B));
    let result = if matches!(op, Op::TUnit) { ID_A } else { ID_RES };
    w.extend([(5 << 16) | OP_ACCESS_CHAIN, ID_PTR_INT, ID_AC_OUT, ID_VAR, ID_C2]);
    w.extend([(3 << 16) | OP_STORE, ID_AC_OUT, result]);
    w.extend([(1 << 16) | OP_RETURN]);
    w.extend([(1 << 16) | OP_FUNCTION_END]);
    w
}

/// The module as bytes (LE words) — what `spirv-val` reads and `vkCreateShaderModule` loads.
pub fn spv_bytes(op: Op) -> Vec<u8> {
    spv_module(op).iter().flat_map(|w| w.to_le_bytes()).collect()
}

// ── The first kernel on the substrate: the GEMV fold. ──────────────────────────────────────────
// Decode is bandwidth-bound (sanguine THE_LATENCY_IS_THE_PATH, measured 2026-07-05), and the
// bandwidth kernel is the matvec. The framework answer to GPU coalescing is LAYOUT AS DATA:
// store W column-major (free at seal time — the transpose is data, not code), give each
// invocation one output row, and the kernel is a bare fold over k — at step k, invocation r
// reads `W[k·M + r]`: consecutive invocations read consecutive addresses, perfectly coalesced.
// No shared memory, no atomics, no scheduler — the fold IS the kernel (`fold_is_one_kernel`,
// sanguine FusionCost.lean).
//
// New words this needs, all cited from spirv.core.grammar.json: OpTypeFloat 22, OpTypeVector 23,
// OpTypeRuntimeArray 29, OpCompositeExtract 81, OpFAdd 129, OpFMul 133, OpULessThan 176,
// OpLoopMerge 246, OpSelectionMerge 247, OpBranch 249, OpBranchConditional 250; Decoration
// ArrayStride = 6, BuiltIn = 11; BuiltIn.GlobalInvocationId = 28; StorageClass Input = 1,
// Function = 7.

const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_EXTENSION: u32 = 10; //     OpExtension (name) — SPV_KHR_integer_dot_product on 1.3
const OP_CONVERT_S_TO_F: u32 = 111; // OpConvertSToF (type, result, operand) — int acc → float
const OP_CONVERT_U_TO_F: u32 = 112; // OpConvertUToF (type, result, operand)
const OP_VECTOR_EXTRACT_DYNAMIC: u32 = 77; // (type, result, vector, index)
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194; // (type, result, base, shift)
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_FADD: u32 = 129;
const OP_FMUL: u32 = 133;
const OP_ULESS_THAN: u32 = 176;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILT_IN: u32 = 11;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const SC_INPUT: u32 = 1;
const SC_FUNCTION: u32 = 7;

// The integer-dot lever (SPV_KHR_integer_dot_product; grammar opcodes/enumerants above).
// OpSUDot(a, w, 4x8) = Σ of 4 products (a signed int8, w unsigned uint8) into one i32 —
// the hardware DP4A/IDP4A, `integerDotProduct4x8BitPackedMixedSignednessAccelerated = true`
// on the 5080. Collapses the q-code inner loop's per-element SHR·AND·I2FP·FFMA (the float tax
// the SASS named) into ONE accelerated instruction per 4 codes; licensed by
// `SealChartFold.fold_in_the_seed_chart` (the integer inner sum, |Σqx| int32-bounded).
const OP_SUDOT: u32 = 4452; //         OpSUDot (type, result, vec1-signed, vec2-unsigned, format)
const CAP_DOT_PRODUCT: u32 = 6019; //  Capability.DotProduct
const CAP_DOT_INPUT_4X8_PACKED: u32 = 6018; // Capability.DotProductInput4x8BitPacked
const PACKED_VEC_4X8: u32 = 0; //      PackedVectorFormat.PackedVectorFormat4x8Bit

/// The weight carrier — **precision is one dial, not a kernel zoo** (sanguine
/// `MetalNative` §7b: the bit width is the applicative, ternary/4-bit/8-bit are the SAME
/// kernel at different α; song `Seed.quantGen`: one mechanism, dialed). Direct carriers
/// (F32, F16) load the weight; chart carriers (Q8, Q4) run the fold in the (code, scale)
/// chart (`SealChartFold.fold_in_the_seed_chart`) — nothing dequantizes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Carrier {
    /// 32-bit float, direct load.
    F32,
    /// 16-bit float, 2 per u32 word, decoded by GLSL.std.450 UnpackHalf2x16 (no 16-bit
    /// storage capability needed — the pack is the same shared-word algebra as the codes).
    F16,
    /// 8-bit unsigned codes, 4 per word, affine per 32-block: `w = d·q + m`.
    Q8,
    /// 4-bit unsigned codes, 8 per word, affine per 32-block.
    Q4,
    /// 2-bit unsigned codes, 16 per word, affine per 32-block — the ternary/trit floor
    /// (`{0,1,2}` codes, `w = scale·(q−1)` gives `{−1,0,+1}`; sanguine `TernaryDP4A`). 4× the
    /// weight density of Q8: the byte lever's terminal DP4A width (`ternary_transport_floor`).
    Q2,
}

impl Carrier {
    /// Elements per u32 word (1 = not packed).
    pub const fn pack(self) -> u32 {
        match self {
            Carrier::F32 => 1,
            Carrier::F16 => 2,
            Carrier::Q8 => 4,
            Carrier::Q4 => 8,
            Carrier::Q2 => 16,
        }
    }
    /// Whether the fold runs in the (code, scale) chart (per-32-block d/m + XS).
    pub const fn is_chart(self) -> bool {
        matches!(self, Carrier::Q8 | Carrier::Q4 | Carrier::Q2)
    }
    /// The code mask for chart carriers.
    pub const fn qmask(self) -> u32 {
        match self {
            Carrier::Q8 => 255,
            Carrier::Q4 => 15,
            Carrier::Q2 => 3,
            _ => 0,
        }
    }
    /// Stable label.
    pub const fn name(self) -> &'static str {
        match self {
            Carrier::F32 => "f32",
            Carrier::F16 => "f16",
            Carrier::Q8 => "q8",
            Carrier::Q4 => "q4",
            Carrier::Q2 => "q2",
        }
    }
    /// Weight bytes per element (params excluded).
    pub const fn bytes_per_elem_x4(self) -> u32 {
        // ×4 to stay integral: 16, 8, 4, 2, 1 quarter-bytes (F32…Q2)
        match self {
            Carrier::F32 => 16,
            Carrier::F16 => 8,
            Carrier::Q8 => 4,
            Carrier::Q4 => 2,
            Carrier::Q2 => 1,
        }
    }
}

/// **The GEMV kernel module — one builder, the carrier is the dial.**
/// `y[r] = Σ_k W[k·M + r] · x[k]` (W column-major), one invocation per row, fp32 accumulate.
///
/// The licenses are theorems (sanguine): `SplitReduce.splitk_exact` (the windowed fold at
/// the emitted bounds) · `stage2_is_the_same_fold` · `colmajor_unit_stride` /
/// `colmajor_reads_once` (at M/pack for packed carriers — one u32 word carries `pack`
/// consecutive rows, shared through L1) · `SealChartFold.fold_in_the_seed_chart` (chart
/// carriers: d·(Σ q·x) + m·(Σ x) per block, the FMA at the block boundary only) ·
/// `MemoryLevelParallelism.latency_hidden` (split-K restores in-flight depth) ·
/// `FusionCost.reduce_fusion_serializes` (the REDUCE stays fanned).
///
/// Bindings at set 0 — direct: 0 = W, 1 = x, 2 = y. Chart: 0 = Wq (u32 words),
/// 1 = x, 2 = y, 3 = DM (INTERLEAVED d,m pairs per (block, row) — one cache line per
/// block-param read, the `GroupProbe.fused_payload_from_one_cell` move: split arrays force
/// a second line), 4 = XS (`Σ_block x`, data). Chart carriers require `k % 32 == 0`,
/// packed carriers `m % pack == 0`.
///
/// Split-K (`segments > 1`): 2D grid, windows in elements (direct) or blocks (chart, so
/// every block lives in one window); partials at `y[s·M + r]`; stage 2 is THIS module at
/// `(m, segments, local, 1, F32)` over the partials with a ones-vector.
pub fn gemv_module(m: u32, k: u32, local: u32, segments: u32, carrier: Carrier) -> Vec<u32> {
    let pack = carrier.pack();
    let chart = carrier.is_chart();
    assert!(m % pack == 0, "m must be divisible by the carrier pack");
    assert!(!chart || k % 32 == 0, "chart carriers need k % 32 == 0");
    let blocks = k / 32;
    // the outer counter's range: elements (direct) or blocks (chart)
    let span = if chart { blocks } else { k };

    // ── ids, hand-laid; `module_walks` + spirv-val gate the layout ──
    const VOID: u32 = 1;
    const FNTY: u32 = 2;
    const UINT: u32 = 3;
    const FLOAT: u32 = 4;
    const BOOL: u32 = 5;
    const UVEC3: u32 = 6;
    const PTR_IN_UVEC3: u32 = 7;
    const GID: u32 = 8;
    const RTA_F: u32 = 9;
    const BUF_F: u32 = 10;
    const PTR_SB_BUF_F: u32 = 11;
    const RTA_U: u32 = 12;
    const BUF_U: u32 = 13;
    const PTR_SB_BUF_U: u32 = 14;
    const W: u32 = 15;
    const X: u32 = 16;
    const OUT: u32 = 17;
    const DM: u32 = 18;
    const XS: u32 = 19;
    const PTR_SB_F: u32 = 20;
    const PTR_SB_U: u32 = 21;
    const PTR_FN_U: u32 = 22;
    const PTR_FN_F: u32 = 23;
    const VEC2F: u32 = 24; //   F16 unpack target
    const GLSL: u32 = 25; //    F16: OpExtInstImport "GLSL.std.450"
    const C_U0: u32 = 26;
    const C_U1: u32 = 27;
    const C_M: u32 = 28;
    const C_WORDS: u32 = 29; // M / pack — the packed row stride
    const C_SPAN: u32 = 30; //  the outer range: K (direct) or K/32 (chart)
    const C_32: u32 = 31;
    const C_LOGP: u32 = 32; //  log2 pack (wordcol shift)
    const C_LMASK: u32 = 33; // pack − 1 (lane mask)
    const C_LOGW: u32 = 34; // log2(32 / pack) (lane → bit-shift multiplier)
    const C_QMASK: u32 = 35;
    const C_F0: u32 = 36;
    const C_SEG: u32 = 37; //   window length (elements or blocks)
    const MAIN: u32 = 38;
    const B_ENTRY: u32 = 39;
    const CVAR: u32 = 40; //    the outer counter (k or b)
    const JVAR: u32 = 41; //    chart inner counter
    const ACCVAR: u32 = 42;
    const ACCQVAR: u32 = 43; // chart code fold
    const GIDV: u32 = 44;
    const R: u32 = 45;
    const WORDCOL: u32 = 46;
    const LANE: u32 = 47;
    const SHAMT: u32 = 48;
    const IN_RANGE: u32 = 49;
    const S: u32 = 50;
    const W0: u32 = 51;
    const WEND_RAW: u32 = 52;
    const OVER: u32 = 53;
    const WEND: u32 = 54;
    const OI1: u32 = 55;
    const OI2: u32 = 56;
    const B_THEN: u32 = 57;
    const B_ENDIF: u32 = 58;
    const B_OHDR: u32 = 59;
    const B_OCHK: u32 = 60;
    const B_OBODY: u32 = 61;
    const B_OCONT: u32 = 62;
    const B_OMERGE: u32 = 63;
    const OCHK_C: u32 = 64;
    const OCOND: u32 = 65;
    const BB: u32 = 66; //      outer counter in the body
    // chart block prelude (DM fused + XS)
    const DM1: u32 = 67;
    const DM2: u32 = 68;
    const DMIDX: u32 = 69;
    const DMIDX1: u32 = 70;
    const PD: u32 = 71;
    const DV: u32 = 72;
    const PM: u32 = 73;
    const MV: u32 = 74;
    const PXS: u32 = 75;
    const XSV: u32 = 76;
    const B_IHDR: u32 = 77;
    const B_ICHK: u32 = 78;
    const B_IBODY: u32 = 79;
    const B_ICONT: u32 = 80;
    const B_IMERGE: u32 = 81;
    const JJ: u32 = 82;
    const ICOND: u32 = 83;
    const KB: u32 = 84;
    const KKI: u32 = 85; //     chart: element index b·32 + j
    // the element decode fragment (one site per module)
    const WIDX1: u32 = 86;
    const WIDX: u32 = 87;
    const PW: u32 = 88;
    const WRAW: u32 = 89; //    f32 value (F32) or u32 word (packed)
    const UNPACKED: u32 = 90; // F16: vec2
    const SHIFTED: u32 = 91; // Q: word >> shamt
    const Q: u32 = 92; //       Q: masked code
    const WVAL: u32 = 93; //    the decoded f32 weight
    const PX: u32 = 94;
    const XV: u32 = 95;
    const PROD: u32 = 96;
    const A0: u32 = 97;
    const A1: u32 = 98;
    const CTR2: u32 = 99;
    const CTRN: u32 = 100;
    // chart inner counter inc + block epilogue
    const J2: u32 = 101;
    const JN: u32 = 102;
    const ACCQF: u32 = 103;
    const DQ: u32 = 104;
    const MXS: u32 = 105;
    const SUM2: u32 = 106;
    const AB0: u32 = 107;
    const AB1: u32 = 108;
    const ACCF: u32 = 109;
    const POUT: u32 = 110;
    const BOUND: u32 = 111;

    let mut w = vec![SPV_MAGIC, SPV_VERSION_1_3, 0, BOUND, 0];
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
    if carrier == Carrier::F16 {
        let glsl = lit_string("GLSL.std.450");
        w.push(((2 + glsl.len() as u32) << 16) | OP_EXT_INST_IMPORT);
        w.push(GLSL);
        w.extend(&glsl);
    }
    w.extend([(3 << 16) | OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450]);
    let main = lit_string("main");
    w.push(((3 + main.len() as u32 + 1) << 16) | OP_ENTRY_POINT);
    w.extend([MODEL_GL_COMPUTE, MAIN]);
    w.extend(&main);
    w.push(GID);
    w.extend([(6 << 16) | OP_EXECUTION_MODE, MAIN, MODE_LOCAL_SIZE, local, 1, 1]);
    // decorations
    w.extend([(4 << 16) | OP_DECORATE, GID, DEC_BUILT_IN, BUILTIN_GLOBAL_INVOCATION_ID]);
    w.extend([(4 << 16) | OP_DECORATE, RTA_F, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, BUF_F, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, BUF_F, 0, DEC_OFFSET, 0]);
    if pack > 1 {
        w.extend([(4 << 16) | OP_DECORATE, RTA_U, DEC_ARRAY_STRIDE, 4]);
        w.extend([(3 << 16) | OP_DECORATE, BUF_U, DEC_BLOCK]);
        w.extend([(5 << 16) | OP_MEMBER_DECORATE, BUF_U, 0, DEC_OFFSET, 0]);
    }
    let bindings: &[(u32, u32)] = if chart {
        &[(W, 0), (X, 1), (OUT, 2), (DM, 3), (XS, 4)]
    } else {
        &[(W, 0), (X, 1), (OUT, 2)]
    };
    for &(var, binding) in bindings {
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0]);
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_BINDING, binding]);
    }
    // types / constants / variables
    w.extend([(2 << 16) | OP_TYPE_VOID, VOID]);
    w.extend([(3 << 16) | OP_TYPE_FUNCTION, FNTY, VOID]);
    w.extend([(4 << 16) | OP_TYPE_INT, UINT, 32, 0]);
    w.extend([(3 << 16) | OP_TYPE_FLOAT, FLOAT, 32]);
    w.extend([(2 << 16) | OP_TYPE_BOOL, BOOL]);
    w.extend([(4 << 16) | OP_TYPE_VECTOR, UVEC3, UINT, 3]);
    if carrier == Carrier::F16 {
        w.extend([(4 << 16) | OP_TYPE_VECTOR, VEC2F, FLOAT, 2]);
    }
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_IN_UVEC3, SC_INPUT, UVEC3]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_IN_UVEC3, GID, SC_INPUT]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, RTA_F, FLOAT]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, BUF_F, RTA_F]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_SB_BUF_F, SC_STORAGE_BUFFER, BUF_F]);
    if pack > 1 {
        w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, RTA_U, UINT]);
        w.extend([(3 << 16) | OP_TYPE_STRUCT, BUF_U, RTA_U]);
        w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_SB_BUF_U, SC_STORAGE_BUFFER, BUF_U]);
        w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_SB_U, SC_STORAGE_BUFFER, UINT]);
    }
    let w_buf_ptr = if pack > 1 { PTR_SB_BUF_U } else { PTR_SB_BUF_F };
    w.extend([(4 << 16) | OP_VARIABLE, w_buf_ptr, W, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, X, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, OUT, SC_STORAGE_BUFFER]);
    if chart {
        w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, DM, SC_STORAGE_BUFFER]);
        w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, XS, SC_STORAGE_BUFFER]);
    }
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_SB_F, SC_STORAGE_BUFFER, FLOAT]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_U, SC_FUNCTION, UINT]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_F, SC_FUNCTION, FLOAT]);
    let mut consts: Vec<(u32, u32)> = vec![
        (C_U0, 0),
        (C_U1, 1),
        (C_M, m),
        (C_SPAN, span),
    ];
    if pack > 1 {
        consts.extend([
            (C_WORDS, m / pack),
            (C_LOGP, pack.trailing_zeros()),
            (C_LMASK, pack - 1),
            (C_LOGW, (32 / pack).trailing_zeros()),
        ]);
    }
    if chart {
        consts.extend([(C_32, 32u32), (C_QMASK, carrier.qmask())]);
    }
    if segments > 1 {
        consts.push((C_SEG, span.div_ceil(segments)));
    }
    for (id, v) in consts {
        w.extend([(4 << 16) | OP_CONSTANT, UINT, id, v]);
    }
    w.extend([(4 << 16) | OP_CONSTANT, FLOAT, C_F0, 0f32.to_bits()]);
    // main / entry
    w.extend([(5 << 16) | OP_FUNCTION, VOID, MAIN, 0, FNTY]);
    w.extend([(2 << 16) | OP_LABEL, B_ENTRY]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_U, CVAR, SC_FUNCTION]);
    if chart {
        w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_U, JVAR, SC_FUNCTION]);
        w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_F, ACCQVAR, SC_FUNCTION]);
    }
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_F, ACCVAR, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_LOAD, UVEC3, GIDV, GID]);
    w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, UINT, R, GIDV, 0]);
    if pack > 1 {
        // the pack algebra: r = pack·(r >> log p) + (r & (pack−1)); bit shift = lane·(32/pack)
        w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, WORDCOL, R, C_LOGP]);
        w.extend([(5 << 16) | OP_BITWISE_AND, UINT, LANE, R, C_LMASK]);
        w.extend([(5 << 16) | OP_SHIFT_LEFT_LOGICAL, UINT, SHAMT, LANE, C_LOGW]);
    }
    if segments > 1 {
        w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, UINT, S, GIDV, 1]);
        w.extend([(5 << 16) | OP_IMUL, UINT, W0, S, C_SEG]);
        w.extend([(5 << 16) | OP_IADD, UINT, WEND_RAW, W0, C_SEG]);
        w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, OVER, C_SPAN, WEND_RAW]);
        w.extend([(6 << 16) | OP_SELECT, UINT, WEND, OVER, C_SPAN, WEND_RAW]);
        w.extend([(5 << 16) | OP_IMUL, UINT, OI1, S, C_M]);
        w.extend([(5 << 16) | OP_IADD, UINT, OI2, OI1, R]);
    }
    w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, IN_RANGE, R, C_M]);
    w.extend([(3 << 16) | OP_SELECTION_MERGE, B_ENDIF, 0]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, IN_RANGE, B_THEN, B_ENDIF]);
    w.extend([(2 << 16) | OP_LABEL, B_THEN]);
    w.extend([(3 << 16) | OP_STORE, CVAR, if segments > 1 { W0 } else { C_U0 }]);
    w.extend([(3 << 16) | OP_STORE, ACCVAR, C_F0]);
    w.extend([(2 << 16) | OP_BRANCH, B_OHDR]);
    // outer loop (over elements for direct, blocks for chart)
    w.extend([(2 << 16) | OP_LABEL, B_OHDR]);
    w.extend([(4 << 16) | OP_LOOP_MERGE, B_OMERGE, B_OCONT, 0]);
    w.extend([(2 << 16) | OP_BRANCH, B_OCHK]);
    w.extend([(2 << 16) | OP_LABEL, B_OCHK]);
    w.extend([(4 << 16) | OP_LOAD, UINT, OCHK_C, CVAR]);
    w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, OCOND, OCHK_C, if segments > 1 { WEND } else { C_SPAN }]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, OCOND, B_OBODY, B_OMERGE]);
    w.extend([(2 << 16) | OP_LABEL, B_OBODY]);
    w.extend([(4 << 16) | OP_LOAD, UINT, BB, CVAR]);

    // the element decode fragment: weight at element index `kid` → f32 in WVAL
    let decode = |w: &mut Vec<u32>, kid: u32| {
        if pack > 1 {
            w.extend([(5 << 16) | OP_IMUL, UINT, WIDX1, kid, C_WORDS]);
            w.extend([(5 << 16) | OP_IADD, UINT, WIDX, WIDX1, WORDCOL]);
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PW, W, C_U0, WIDX]);
            w.extend([(4 << 16) | OP_LOAD, UINT, WRAW, PW]);
        } else {
            w.extend([(5 << 16) | OP_IMUL, UINT, WIDX1, kid, C_M]);
            w.extend([(5 << 16) | OP_IADD, UINT, WIDX, WIDX1, R]);
            w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PW, W, C_U0, WIDX]);
            w.extend([(4 << 16) | OP_LOAD, FLOAT, WVAL, PW]);
        }
        match carrier {
            Carrier::F32 => {}
            Carrier::F16 => {
                // GLSL.std.450 UnpackHalf2x16 = 62 (extinst grammar); dynamic lane extract
                w.extend([(6 << 16) | OP_EXT_INST, VEC2F, UNPACKED, GLSL, GLSL_UNPACK_HALF2X16, WRAW]);
                w.extend([(5 << 16) | OP_VECTOR_EXTRACT_DYNAMIC, FLOAT, WVAL, UNPACKED, LANE]);
            }
            Carrier::Q8 | Carrier::Q4 | Carrier::Q2 => {
                w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, SHIFTED, WRAW, SHAMT]);
                w.extend([(5 << 16) | OP_BITWISE_AND, UINT, Q, SHIFTED, C_QMASK]);
                w.extend([(4 << 16) | OP_CONVERT_U_TO_F, FLOAT, WVAL, Q]);
            }
        }
    };
    // multiply by x[kid] and fold into `acc_var`
    let fma = |w: &mut Vec<u32>, kid: u32, acc_var: u32| {
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PX, X, C_U0, kid]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, XV, PX]);
        w.extend([(5 << 16) | OP_FMUL, FLOAT, PROD, WVAL, XV]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, A0, acc_var]);
        w.extend([(5 << 16) | OP_FADD, FLOAT, A1, A0, PROD]);
        w.extend([(3 << 16) | OP_STORE, acc_var, A1]);
    };

    if chart {
        // block prelude: the FUSED (d, m) pair — adjacent slots, one line
        // (`GroupProbe.fused_payload_from_one_cell`) — and the block's Σx
        w.extend([(5 << 16) | OP_IMUL, UINT, DM1, BB, C_M]);
        w.extend([(5 << 16) | OP_IADD, UINT, DM2, DM1, R]);
        w.extend([(5 << 16) | OP_IADD, UINT, DMIDX, DM2, DM2]); // 2·(b·M + r)
        w.extend([(5 << 16) | OP_IADD, UINT, DMIDX1, DMIDX, C_U1]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PD, DM, C_U0, DMIDX]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, DV, PD]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PM, DM, C_U0, DMIDX1]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, MV, PM]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PXS, XS, C_U0, BB]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, XSV, PXS]);
        w.extend([(3 << 16) | OP_STORE, ACCQVAR, C_F0]);
        w.extend([(3 << 16) | OP_STORE, JVAR, C_U0]);
        w.extend([(2 << 16) | OP_BRANCH, B_IHDR]);
        // inner loop: the code fold
        w.extend([(2 << 16) | OP_LABEL, B_IHDR]);
        w.extend([(4 << 16) | OP_LOOP_MERGE, B_IMERGE, B_ICONT, 0]);
        w.extend([(2 << 16) | OP_BRANCH, B_ICHK]);
        w.extend([(2 << 16) | OP_LABEL, B_ICHK]);
        w.extend([(4 << 16) | OP_LOAD, UINT, JJ, JVAR]);
        w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, ICOND, JJ, C_32]);
        w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, ICOND, B_IBODY, B_IMERGE]);
        w.extend([(2 << 16) | OP_LABEL, B_IBODY]);
        w.extend([(5 << 16) | OP_IMUL, UINT, KB, BB, C_32]);
        w.extend([(5 << 16) | OP_IADD, UINT, KKI, KB, JJ]);
        decode(&mut w, KKI);
        fma(&mut w, KKI, ACCQVAR);
        w.extend([(2 << 16) | OP_BRANCH, B_ICONT]);
        w.extend([(2 << 16) | OP_LABEL, B_ICONT]);
        w.extend([(4 << 16) | OP_LOAD, UINT, J2, JVAR]);
        w.extend([(5 << 16) | OP_IADD, UINT, JN, J2, C_U1]);
        w.extend([(3 << 16) | OP_STORE, JVAR, JN]);
        w.extend([(2 << 16) | OP_BRANCH, B_IHDR]);
        // block epilogue: acc += d·(Σ q·x) + m·XS_b (`fold_in_the_seed_chart`)
        w.extend([(2 << 16) | OP_LABEL, B_IMERGE]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, ACCQF, ACCQVAR]);
        w.extend([(5 << 16) | OP_FMUL, FLOAT, DQ, DV, ACCQF]);
        w.extend([(5 << 16) | OP_FMUL, FLOAT, MXS, MV, XSV]);
        w.extend([(5 << 16) | OP_FADD, FLOAT, SUM2, DQ, MXS]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, AB0, ACCVAR]);
        w.extend([(5 << 16) | OP_FADD, FLOAT, AB1, AB0, SUM2]);
        w.extend([(3 << 16) | OP_STORE, ACCVAR, AB1]);
        w.extend([(2 << 16) | OP_BRANCH, B_OCONT]);
    } else {
        decode(&mut w, BB);
        fma(&mut w, BB, ACCVAR);
        w.extend([(2 << 16) | OP_BRANCH, B_OCONT]);
    }
    w.extend([(2 << 16) | OP_LABEL, B_OCONT]);
    w.extend([(4 << 16) | OP_LOAD, UINT, CTR2, CVAR]);
    w.extend([(5 << 16) | OP_IADD, UINT, CTRN, CTR2, C_U1]);
    w.extend([(3 << 16) | OP_STORE, CVAR, CTRN]);
    w.extend([(2 << 16) | OP_BRANCH, B_OHDR]);
    w.extend([(2 << 16) | OP_LABEL, B_OMERGE]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, ACCF, ACCVAR]);
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, POUT, OUT, C_U0, if segments > 1 { OI2 } else { R }]);
    w.extend([(3 << 16) | OP_STORE, POUT, ACCF]);
    w.extend([(2 << 16) | OP_BRANCH, B_ENDIF]);
    w.extend([(2 << 16) | OP_LABEL, B_ENDIF]);
    w.extend([(1 << 16) | OP_RETURN]);
    w.extend([(1 << 16) | OP_FUNCTION_END]);
    w
}

/// The GEMV module as bytes.
pub fn gemv_bytes(m: u32, k: u32, local: u32, segments: u32, carrier: Carrier) -> Vec<u8> {
    gemv_module(m, k, local, segments, carrier).iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// **The integer-dot GEMV — the chart fold in its native form** (`SealChartFold`, headline).
/// The float chart path (Q8/Q4 in [`gemv_module`]) dequantizes every code to fp32 and does a
/// float FMA per element — the SASS named that inner loop `SHR·AND·I2FP·FFMA`, the float tax.
/// The theorem says the fold *is* integer in the (code, scale) chart:
/// `Σ (d·q + m)·x = d·(Σ q·x) + m·(Σ x)`, with `Σ q·x` an int32-bounded integer sum. This
/// module computes that inner sum with [`OP_SUDOT`] (DP4A, hardware-accelerated on the 5080):
/// one instruction folds 4 codes × 4 int8 activations into one i32. One float multiply-add
/// per *block* (32 codes), not per element.
///
/// **The layout is k-packed** (not the row-packed [`gemv_module`] chart): weight word
/// `W[c·M + r]` holds the 4 uint8 codes at `k = 4c … 4c+3` for row `r` — so consecutive rows
/// read consecutive words (coalesced, `colmajor_unit_stride`) *and* each thread owns a whole
/// word (this is the "word-per-thread" lever — 8 chunks per 32-block, not 32 elements, killing
/// the per-element address IMAD). Activations `XQ[c]` = 4 int8 at the same k, broadcast. The
/// scale `d` is premultiplied by the activation scale on the host (`d' = d·sx`), so the chart
/// stays `d'·(Σ q·xq) + m·(Σ x)` with the activation quantization folded into `d'` — no extra
/// binding. Bindings: 0 = W (u32 codes, k-packed), 1 = XQ (u32 int8 activations), 2 = y,
/// 3 = DM (interleaved d', m per block·row), 4 = XS (`Σ_block x`, true fp32).
///
/// **The carrier is the dial** (`MetalNative` §7b): Q8 packs 4 uint8 codes per word (one DP4A),
/// Q4 packs 8 nibbles per word (half the transport — the energy floor is bytes moved, not
/// arithmetic; measured, the SASS's transport ops dominate once the float tax is gone). Q4 feeds
/// DP4A by splitting the word into even/odd nibbles (`w & 0x0F0F0F0F` and `(w>>4) & 0x0F0F0F0F`),
/// two `OpSUDot` per word against deinterleaved activation words — the split is 3 ops per 8
/// codes, amortized, versus the float path's ~4 ops *per* code. `k % 32 == 0` required.
/// Split-K as [`gemv_module`].
pub fn gemv_dp4a_module(m: u32, k: u32, local: u32, segments: u32, carrier: Carrier) -> Vec<u32> {
    gemv_dp4a_module_dyn(m, k, local, segments, carrier, false)
}

/// [`gemv_dp4a_module`] with an optional DYNAMIC activation scale (binding 5 = `sx`, one float
/// PER 32-BLOCK): the decode loop int8-quantizes activations per token on the device with a
/// per-block scale (a single global scale is destroyed by activation outliers — measured
/// 7.9 rel dev on qwen0.5b logits), so `d` stays RAW in DM and the block epilogue multiplies
/// `d·(Σ q·xq)·sx[b]` at runtime. In this form DM is also **f16-packed** — one u32 word
/// `f16(d) | f16(lo)<<16` per (block, row), halving the block-param traffic (at q2 the f32
/// params equalled the codes themselves — 2 GB/token on an 8B). `dyn_sx = false` is the
/// bench's premultiplied f32 form, byte-identical.
pub fn gemv_dp4a_module_dyn(m: u32, k: u32, local: u32, segments: u32, carrier: Carrier, dyn_sx: bool) -> Vec<u32> {
    assert!(k % 32 == 0, "chart carriers need k % 32 == 0");
    assert!(carrier.is_chart(), "DP4A is a chart carrier (Q8/Q4/Q2)");
    let codes_per_word = carrier.pack(); //  Q8 → 4, Q4 → 8, Q2 → 16
    let dots_per_word = codes_per_word / 4; // Q8 → 1, Q4 → 2, Q2 → 4 (codes per byte lane)
    let cpb = 32 / codes_per_word; //         weight words per 32-block: Q8 → 8, Q4 → 4, Q2 → 2
    let wbits = 32 / codes_per_word; //       bits per code: Q8 → 8, Q4 → 4, Q2 → 2
    let byte_mask = 0x0101_0101u32 * ((1u32 << wbits) - 1); // per-byte code mask: FF / 0F / 03
    let split = dots_per_word > 1; //         Q4/Q2 mask-split the word; Q8 uses it whole
    let blocks = k / 32; // outer range (one 32-code block per iteration)

    const VOID: u32 = 1;
    const FNTY: u32 = 2;
    const UINT: u32 = 3;
    const SINT: u32 = 4; //     signed i32: the DP4A result + code-fold accumulator
    const FLOAT: u32 = 5;
    const BOOL: u32 = 6;
    const UVEC3: u32 = 7;
    const PTR_IN_UVEC3: u32 = 8;
    const GID: u32 = 9;
    const RTA_U: u32 = 10;
    const BUF_U: u32 = 11;
    const PTR_SB_BUF_U: u32 = 12;
    const RTA_F: u32 = 13;
    const BUF_F: u32 = 14;
    const PTR_SB_BUF_F: u32 = 15;
    const W: u32 = 16;
    const XQ: u32 = 17;
    const OUT: u32 = 18;
    const DM: u32 = 19;
    const XS: u32 = 20;
    const PTR_SB_U: u32 = 21;
    const PTR_SB_F: u32 = 22;
    const PTR_FN_U: u32 = 23;
    const PTR_FN_S: u32 = 24;
    const PTR_FN_F: u32 = 25;
    const C_U0: u32 = 26;
    const C_U1: u32 = 27;
    const C_M: u32 = 28;
    const C_BLOCKS: u32 = 29;
    const C_CPB: u32 = 30; //   chunks per 32-block (Q8 → 8, Q4 → 4)
    const C_F0: u32 = 31;
    const C_S0: u32 = 32; //    sint 0 (the integer accumulator's zero)
    const C_SEG: u32 = 33; //   split-K window length in blocks
    const C_DOTS: u32 = 34; //  dots per word (Q4 → 2; activation stride within a chunk)
    const C_NIBMASK: u32 = 35; // per-byte code mask (0F0F… Q4 / 0303… Q2); phase shifts at 181..183
    const MAIN: u32 = 40;
    const B_ENTRY: u32 = 41;
    const CVAR: u32 = 42; //    outer counter (block b)
    const JVAR: u32 = 43; //    inner counter (chunk cj in 0..8)
    const ACCQVAR: u32 = 44; // sint code-fold accumulator (per block)
    const ACCVAR: u32 = 45; //  float output accumulator
    const GIDV: u32 = 46;
    const R: u32 = 47;
    const S: u32 = 48;
    const W0: u32 = 49;
    const WEND_RAW: u32 = 50;
    const OVER: u32 = 51;
    const WEND: u32 = 52;
    const OI1: u32 = 53;
    const OI2: u32 = 54;
    const IN_RANGE: u32 = 55;
    const B_THEN: u32 = 56;
    const B_ENDIF: u32 = 57;
    const B_OHDR: u32 = 58;
    const B_OCHK: u32 = 59;
    const B_OBODY: u32 = 60;
    const B_OCONT: u32 = 61;
    const B_OMERGE: u32 = 62;
    const OCHK_C: u32 = 63;
    const OCOND: u32 = 64;
    const BB: u32 = 65;
    // block prelude (fused d',m + XS)
    const DM1: u32 = 66;
    const DM2: u32 = 67;
    const DMIDX: u32 = 68;
    const DMIDX1: u32 = 69;
    const PD: u32 = 70;
    const DV: u32 = 71;
    const PM: u32 = 72;
    const MV: u32 = 73;
    const PXS: u32 = 74;
    const XSV: u32 = 75;
    const B_IHDR: u32 = 76;
    const B_ICHK: u32 = 77;
    const B_IBODY: u32 = 78;
    const B_ICONT: u32 = 79;
    const B_IMERGE: u32 = 80;
    const JJ: u32 = 81;
    const ICOND: u32 = 82;
    const CBASE: u32 = 83; //   b·cpb
    const CC: u32 = 84; //      chunk index c = b·cpb + cj
    const WIDX1: u32 = 85; //   c·M
    const WIDX: u32 = 86; //    c·M + r
    const PW: u32 = 87;
    const WWORD: u32 = 88; //   the packed codes (4 bytes Q8, 8 nibbles Q4)
    const CDOTS: u32 = 89; //   dpw·c — the phase activation base index (split carriers)
    // The per-phase DP4A temporaries live at ids `200 + l·8 + {0..7}` (allocated in the inner
    // loop); the shift constants `wbits·l` at `181..183`. Q8 uses one phase (the word whole).
    const J2: u32 = 115;
    const JN: u32 = 116;
    // block epilogue: acc += d'·float(Σqx) + m·XS
    const ACCQF_S: u32 = 96;
    const ACCQF: u32 = 97;
    const DQ: u32 = 98;
    const MXS: u32 = 99;
    const SUM2: u32 = 100;
    const AB0: u32 = 101;
    const AB1: u32 = 102;
    const CTR2: u32 = 103;
    const CTRN: u32 = 104;
    const ACCF: u32 = 105;
    const POUT: u32 = 106;
    const SXBUF: u32 = 36; //  dyn_sx: the activation-scale SSBO (binding 5)
    const PSX: u32 = 37;
    const SXV: u32 = 38;
    const DQS: u32 = 39; //    dyn_sx: (d·Σqx)·sx
    const GLSL: u32 = 117; //  dyn_sx: GLSL.std.450 (UnpackHalf2x16 for the f16 DM pair)
    const VEC2F: u32 = 118;
    const DMW: u32 = 119; //   the packed (d, lo) word
    const DMUNP: u32 = 120; // its vec2 unpack
    const BOUND: u32 = 260; // phase temporaries live at 200 + l·8 (l ≤ 3) → ≤ 231; shifts 181..183

    let mut w = vec![SPV_MAGIC, SPV_VERSION_1_3, 0, BOUND, 0];
    // capabilities → extensions → imports → memory model (the spec's logical-layout order)
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_DOT_PRODUCT]);
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_DOT_INPUT_4X8_PACKED]);
    let ext = lit_string("SPV_KHR_integer_dot_product");
    w.push(((1 + ext.len() as u32) << 16) | OP_EXTENSION);
    w.extend(&ext);
    if dyn_sx {
        let g = lit_string("GLSL.std.450");
        w.push(((2 + g.len() as u32) << 16) | OP_EXT_INST_IMPORT);
        w.push(GLSL);
        w.extend(&g);
    }
    w.extend([(3 << 16) | OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450]);
    let main = lit_string("main");
    w.push(((3 + main.len() as u32 + 1) << 16) | OP_ENTRY_POINT);
    w.extend([MODEL_GL_COMPUTE, MAIN]);
    w.extend(&main);
    w.push(GID);
    w.extend([(6 << 16) | OP_EXECUTION_MODE, MAIN, MODE_LOCAL_SIZE, local, 1, 1]);
    // decorations
    w.extend([(4 << 16) | OP_DECORATE, GID, DEC_BUILT_IN, BUILTIN_GLOBAL_INVOCATION_ID]);
    w.extend([(4 << 16) | OP_DECORATE, RTA_U, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, BUF_U, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, BUF_U, 0, DEC_OFFSET, 0]);
    w.extend([(4 << 16) | OP_DECORATE, RTA_F, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, BUF_F, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, BUF_F, 0, DEC_OFFSET, 0]);
    let mut binds: Vec<(u32, u32)> = vec![(W, 0u32), (XQ, 1), (OUT, 2), (DM, 3), (XS, 4)];
    if dyn_sx {
        binds.push((SXBUF, 5));
    }
    for (var, binding) in binds {
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0]);
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_BINDING, binding]);
    }
    // types
    w.extend([(2 << 16) | OP_TYPE_VOID, VOID]);
    w.extend([(3 << 16) | OP_TYPE_FUNCTION, FNTY, VOID]);
    w.extend([(4 << 16) | OP_TYPE_INT, UINT, 32, 0]);
    w.extend([(4 << 16) | OP_TYPE_INT, SINT, 32, 1]);
    w.extend([(3 << 16) | OP_TYPE_FLOAT, FLOAT, 32]);
    w.extend([(2 << 16) | OP_TYPE_BOOL, BOOL]);
    w.extend([(4 << 16) | OP_TYPE_VECTOR, UVEC3, UINT, 3]);
    if dyn_sx {
        w.extend([(4 << 16) | OP_TYPE_VECTOR, VEC2F, FLOAT, 2]);
    }
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_IN_UVEC3, SC_INPUT, UVEC3]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_IN_UVEC3, GID, SC_INPUT]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, RTA_U, UINT]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, BUF_U, RTA_U]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_SB_BUF_U, SC_STORAGE_BUFFER, BUF_U]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, RTA_F, FLOAT]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, BUF_F, RTA_F]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_SB_BUF_F, SC_STORAGE_BUFFER, BUF_F]);
    // variables: W, XQ (+ f16-packed DM when dyn) are uint buffers; the rest float
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_U, W, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_U, XQ, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, OUT, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_VARIABLE, if dyn_sx { PTR_SB_BUF_U } else { PTR_SB_BUF_F }, DM, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, XS, SC_STORAGE_BUFFER]);
    if dyn_sx {
        w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, SXBUF, SC_STORAGE_BUFFER]);
    }
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_SB_U, SC_STORAGE_BUFFER, UINT]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_SB_F, SC_STORAGE_BUFFER, FLOAT]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_U, SC_FUNCTION, UINT]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_S, SC_FUNCTION, SINT]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_F, SC_FUNCTION, FLOAT]);
    // constants
    let mut consts: Vec<(u32, u32)> = vec![(C_U0, 0), (C_U1, 1), (C_M, m), (C_BLOCKS, blocks), (C_CPB, cpb)];
    if split {
        consts.push((C_DOTS, dots_per_word)); //      activation stride = dots per word
        consts.push((C_NIBMASK, byte_mask)); //       per-byte code mask (0F0F… / 0303…)
        for l in 1..dots_per_word {
            consts.push((180 + l, wbits * l)); //     shift amount wbits·l for phase l (ids 181..183)
        }
    }
    if segments > 1 {
        consts.push((C_SEG, blocks.div_ceil(segments)));
    }
    for (id, v) in consts {
        w.extend([(4 << 16) | OP_CONSTANT, UINT, id, v]);
    }
    w.extend([(4 << 16) | OP_CONSTANT, FLOAT, C_F0, 0f32.to_bits()]);
    w.extend([(4 << 16) | OP_CONSTANT, SINT, C_S0, 0]);
    // main
    w.extend([(5 << 16) | OP_FUNCTION, VOID, MAIN, 0, FNTY]);
    w.extend([(2 << 16) | OP_LABEL, B_ENTRY]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_U, CVAR, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_U, JVAR, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_S, ACCQVAR, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_F, ACCVAR, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_LOAD, UVEC3, GIDV, GID]);
    w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, UINT, R, GIDV, 0]);
    if segments > 1 {
        w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, UINT, S, GIDV, 1]);
        w.extend([(5 << 16) | OP_IMUL, UINT, W0, S, C_SEG]);
        w.extend([(5 << 16) | OP_IADD, UINT, WEND_RAW, W0, C_SEG]);
        w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, OVER, C_BLOCKS, WEND_RAW]);
        w.extend([(6 << 16) | OP_SELECT, UINT, WEND, OVER, C_BLOCKS, WEND_RAW]);
        w.extend([(5 << 16) | OP_IMUL, UINT, OI1, S, C_M]);
        w.extend([(5 << 16) | OP_IADD, UINT, OI2, OI1, R]);
    }
    w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, IN_RANGE, R, C_M]);
    w.extend([(3 << 16) | OP_SELECTION_MERGE, B_ENDIF, 0]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, IN_RANGE, B_THEN, B_ENDIF]);
    w.extend([(2 << 16) | OP_LABEL, B_THEN]);
    w.extend([(3 << 16) | OP_STORE, CVAR, if segments > 1 { W0 } else { C_U0 }]);
    w.extend([(3 << 16) | OP_STORE, ACCVAR, C_F0]);
    w.extend([(2 << 16) | OP_BRANCH, B_OHDR]);
    // outer loop over 32-blocks
    w.extend([(2 << 16) | OP_LABEL, B_OHDR]);
    w.extend([(4 << 16) | OP_LOOP_MERGE, B_OMERGE, B_OCONT, 0]);
    w.extend([(2 << 16) | OP_BRANCH, B_OCHK]);
    w.extend([(2 << 16) | OP_LABEL, B_OCHK]);
    w.extend([(4 << 16) | OP_LOAD, UINT, OCHK_C, CVAR]);
    w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, OCOND, OCHK_C, if segments > 1 { WEND } else { C_BLOCKS }]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, OCOND, B_OBODY, B_OMERGE]);
    w.extend([(2 << 16) | OP_LABEL, B_OBODY]);
    w.extend([(4 << 16) | OP_LOAD, UINT, BB, CVAR]);
    // block prelude: fused (d', m) — dyn: ONE f16-packed word; bench: two f32 slots — and Σx
    w.extend([(5 << 16) | OP_IMUL, UINT, DM1, BB, C_M]);
    w.extend([(5 << 16) | OP_IADD, UINT, DM2, DM1, R]);
    if dyn_sx {
        // f16-packed DM: one u32 word (d16 | lo16<<16) per (block,row), col-major idx = b·M + R (DM2)
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PD, DM, C_U0, DM2]);
        w.extend([(4 << 16) | OP_LOAD, UINT, DMW, PD]);
        w.extend([(6 << 16) | OP_EXT_INST, VEC2F, DMUNP, GLSL, 62, DMW]); // UnpackHalf2x16 → (d, lo)
        w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, FLOAT, DV, DMUNP, 0]);
        w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, FLOAT, MV, DMUNP, 1]);
    } else {
        w.extend([(5 << 16) | OP_IADD, UINT, DMIDX, DM2, DM2]);
        w.extend([(5 << 16) | OP_IADD, UINT, DMIDX1, DMIDX, C_U1]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PD, DM, C_U0, DMIDX]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, DV, PD]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PM, DM, C_U0, DMIDX1]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, MV, PM]);
    }
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PXS, XS, C_U0, BB]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, XSV, PXS]);
    if dyn_sx {
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PSX, SXBUF, C_U0, BB]);
        w.extend([(4 << 16) | OP_LOAD, FLOAT, SXV, PSX]);
    }
    w.extend([(3 << 16) | OP_STORE, ACCQVAR, C_S0]);
    w.extend([(3 << 16) | OP_STORE, JVAR, C_U0]);
    w.extend([(2 << 16) | OP_BRANCH, B_IHDR]);
    // inner loop: cpb chunks; each a weight word → 1 (Q8) or 2 (Q4) DP4A (c = b·cpb + cj)
    w.extend([(2 << 16) | OP_LABEL, B_IHDR]);
    w.extend([(4 << 16) | OP_LOOP_MERGE, B_IMERGE, B_ICONT, 0]);
    w.extend([(2 << 16) | OP_BRANCH, B_ICHK]);
    w.extend([(2 << 16) | OP_LABEL, B_ICHK]);
    w.extend([(4 << 16) | OP_LOAD, UINT, JJ, JVAR]);
    w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, ICOND, JJ, C_CPB]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, ICOND, B_IBODY, B_IMERGE]);
    w.extend([(2 << 16) | OP_LABEL, B_IBODY]);
    w.extend([(5 << 16) | OP_IMUL, UINT, CBASE, BB, C_CPB]);
    w.extend([(5 << 16) | OP_IADD, UINT, CC, CBASE, JJ]);
    // weight word W[c·M + r] (coalesced across r) — one load, 4 (Q8) or 8 (Q4) codes
    w.extend([(5 << 16) | OP_IMUL, UINT, WIDX1, CC, C_M]);
    w.extend([(5 << 16) | OP_IADD, UINT, WIDX, WIDX1, R]);
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, PW, W, C_U0, WIDX]);
    w.extend([(4 << 16) | OP_LOAD, UINT, WWORD, PW]);
    // The N-way split: `dots_per_word` DP4A per weight word. Phase l extracts one code per byte
    // via `(WWORD >> wbits·l) & byte_mask` — Q8 (dpw=1) dots the word whole; Q4 (dpw=2) is even/odd
    // nibbles; Q2 (dpw=4) is the four 2-bit phases (the ternary/trit floor). Each phase dots against
    // the deinterleaved activation word XQ[dpw·c + l]; same accumulator, 8 code·MACs per 32-block.
    // Per-phase temporaries live at ids 200 + l·8 + {0:src,1:shifted,2:xqidx,3:pxw,4:xw,5:dot,6,7}.
    let mut xq_cur = CC;
    if split {
        w.extend([(5 << 16) | OP_IMUL, UINT, CDOTS, CC, C_DOTS]); // CDOTS = dpw·c
        xq_cur = CDOTS;
    }
    for l in 0..dots_per_word {
        let p = 200 + l * 8;
        let xqi = if l == 0 {
            xq_cur
        } else {
            w.extend([(5 << 16) | OP_IADD, UINT, p + 2, xq_cur, C_U1]); // XQ index += 1
            xq_cur = p + 2;
            p + 2
        };
        // SRC: the codes this phase dots (4, one per byte). Q8: the word whole.
        let src = if !split {
            WWORD
        } else if l == 0 {
            w.extend([(5 << 16) | OP_BITWISE_AND, UINT, p, WWORD, C_NIBMASK]);
            p
        } else {
            w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, UINT, p + 1, WWORD, 180 + l]);
            w.extend([(5 << 16) | OP_BITWISE_AND, UINT, p, p + 1, C_NIBMASK]);
            p
        };
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_U, p + 3, XQ, C_U0, xqi]);
        w.extend([(4 << 16) | OP_LOAD, UINT, p + 4, p + 3]);
        w.extend([(6 << 16) | OP_SUDOT, SINT, p + 5, p + 4, src, PACKED_VEC_4X8]);
        w.extend([(4 << 16) | OP_LOAD, SINT, p + 6, ACCQVAR]);
        w.extend([(5 << 16) | OP_IADD, SINT, p + 7, p + 6, p + 5]);
        w.extend([(3 << 16) | OP_STORE, ACCQVAR, p + 7]);
    }
    w.extend([(2 << 16) | OP_BRANCH, B_ICONT]);
    w.extend([(2 << 16) | OP_LABEL, B_ICONT]);
    w.extend([(4 << 16) | OP_LOAD, UINT, J2, JVAR]);
    w.extend([(5 << 16) | OP_IADD, UINT, JN, J2, C_U1]);
    w.extend([(3 << 16) | OP_STORE, JVAR, JN]);
    w.extend([(2 << 16) | OP_BRANCH, B_IHDR]);
    // block epilogue: acc += d'·float(Σqx) + m·XS_b
    w.extend([(2 << 16) | OP_LABEL, B_IMERGE]);
    w.extend([(4 << 16) | OP_LOAD, SINT, ACCQF_S, ACCQVAR]);
    w.extend([(4 << 16) | OP_CONVERT_S_TO_F, FLOAT, ACCQF, ACCQF_S]);
    w.extend([(5 << 16) | OP_FMUL, FLOAT, DQ, DV, ACCQF]);
    let dq_final = if dyn_sx {
        w.extend([(5 << 16) | OP_FMUL, FLOAT, DQS, DQ, SXV]);
        DQS
    } else {
        DQ
    };
    w.extend([(5 << 16) | OP_FMUL, FLOAT, MXS, MV, XSV]);
    w.extend([(5 << 16) | OP_FADD, FLOAT, SUM2, dq_final, MXS]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, AB0, ACCVAR]);
    w.extend([(5 << 16) | OP_FADD, FLOAT, AB1, AB0, SUM2]);
    w.extend([(3 << 16) | OP_STORE, ACCVAR, AB1]);
    w.extend([(2 << 16) | OP_BRANCH, B_OCONT]);
    w.extend([(2 << 16) | OP_LABEL, B_OCONT]);
    w.extend([(4 << 16) | OP_LOAD, UINT, CTR2, CVAR]);
    w.extend([(5 << 16) | OP_IADD, UINT, CTRN, CTR2, C_U1]);
    w.extend([(3 << 16) | OP_STORE, CVAR, CTRN]);
    w.extend([(2 << 16) | OP_BRANCH, B_OHDR]);
    w.extend([(2 << 16) | OP_LABEL, B_OMERGE]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, ACCF, ACCVAR]);
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, POUT, OUT, C_U0, if segments > 1 { OI2 } else { R }]);
    w.extend([(3 << 16) | OP_STORE, POUT, ACCF]);
    w.extend([(2 << 16) | OP_BRANCH, B_ENDIF]);
    w.extend([(2 << 16) | OP_LABEL, B_ENDIF]);
    w.extend([(1 << 16) | OP_RETURN]);
    w.extend([(1 << 16) | OP_FUNCTION_END]);
    w
}

/// The integer-dot GEMV module as bytes.
pub fn gemv_dp4a_bytes(m: u32, k: u32, local: u32, segments: u32, carrier: Carrier) -> Vec<u8> {
    gemv_dp4a_module(m, k, local, segments, carrier).iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The dynamic-activation-scale integer-dot GEMV as bytes (binding 5 = `sx[0]`).
pub fn gemv_dp4a_dyn_bytes(m: u32, k: u32, local: u32, segments: u32, carrier: Carrier) -> Vec<u8> {
    gemv_dp4a_module_dyn(m, k, local, segments, carrier, true).iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// **RMSNorm** — `out[i] = x[i] · rsqrt(mean(x²) + eps) · w[i]`, the transformer's per-token norm.
/// One invocation folds the whole n-vector (two passes: sum-of-squares, then the scale); tiny next
/// to the weight GEMVs at batch-1, correctness over speed. Bindings: 0 = x, 1 = w (gain), 2 = out,
/// all f32 runtime arrays; dispatch (1,1,1). Hand-emitted SPIR-V (no glslang, no CUDA) — the glue
/// kernels join the GEMV as our own Vulkan compute, vendor-neutral.
pub fn rmsnorm_module(n: u32, eps: f32) -> Vec<u32> {
    const GLSL_INVERSE_SQRT: u32 = 32; // GLSL.std.450 InverseSqrt (rsqrt) — no runtime divide
    const VOID: u32 = 1; const FNTY: u32 = 2; const UINT: u32 = 3; const FLOAT: u32 = 4;
    const BOOL: u32 = 5; const RTA_F: u32 = 9; const BUF_F: u32 = 10; const PTR_SB_BUF_F: u32 = 11;
    const X: u32 = 12; const W: u32 = 13; const OUT: u32 = 14; const PTR_SB_F: u32 = 15;
    const PTR_FN_F: u32 = 16; const PTR_FN_U: u32 = 17; const GLSL: u32 = 18;
    const C_N: u32 = 20; const C_U0: u32 = 21; const C_U1: u32 = 22; const C_INVN: u32 = 23;
    const C_EPS: u32 = 24; const C_F0: u32 = 25;
    const MAIN: u32 = 30; const ENTRY: u32 = 31; const ACCVAR: u32 = 32; const IVAR: u32 = 33;
    const L1HDR: u32 = 34; const L1CHK: u32 = 35; const L1BODY: u32 = 36; const L1CONT: u32 = 37;
    const L1MERGE: u32 = 38; const II: u32 = 39; const COND1: u32 = 40; const PX: u32 = 41;
    const XV: u32 = 42; const SQ: u32 = 43; const A0: u32 = 44; const A1: u32 = 45; const I2: u32 = 46;
    const IN: u32 = 47; const ACC: u32 = 48; const MEANSQ: u32 = 49; const MSEPS: u32 = 50;
    const INV: u32 = 51; const L2HDR: u32 = 52; const L2CHK: u32 = 53; const L2BODY: u32 = 54;
    const L2CONT: u32 = 55; const L2MERGE: u32 = 56; const JJ: u32 = 57; const COND2: u32 = 58;
    const PX2: u32 = 59; const XV2: u32 = 60; const PW: u32 = 61; const WV: u32 = 62; const TT: u32 = 63;
    const OO: u32 = 64; const PO: u32 = 65; const J2: u32 = 66; const JN: u32 = 67; const BOUND: u32 = 70;

    let mut w = vec![SPV_MAGIC, SPV_VERSION_1_3, 0, BOUND, 0];
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
    let glsl = lit_string("GLSL.std.450");
    w.push(((2 + glsl.len() as u32) << 16) | OP_EXT_INST_IMPORT);
    w.push(GLSL);
    w.extend(&glsl);
    w.extend([(3 << 16) | OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450]);
    let main = lit_string("main");
    w.push(((3 + main.len() as u32) << 16) | OP_ENTRY_POINT);
    w.extend([MODEL_GL_COMPUTE, MAIN]);
    w.extend(&main);
    w.extend([(6 << 16) | OP_EXECUTION_MODE, MAIN, MODE_LOCAL_SIZE, 1, 1, 1]);
    w.extend([(4 << 16) | OP_DECORATE, RTA_F, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, BUF_F, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, BUF_F, 0, DEC_OFFSET, 0]);
    for (v, b) in [(X, 0u32), (W, 1), (OUT, 2)] {
        w.extend([(4 << 16) | OP_DECORATE, v, DEC_DESCRIPTOR_SET, 0]);
        w.extend([(4 << 16) | OP_DECORATE, v, DEC_BINDING, b]);
    }
    w.extend([(2 << 16) | OP_TYPE_VOID, VOID]);
    w.extend([(3 << 16) | OP_TYPE_FUNCTION, FNTY, VOID]);
    w.extend([(4 << 16) | OP_TYPE_INT, UINT, 32, 0]);
    w.extend([(3 << 16) | OP_TYPE_FLOAT, FLOAT, 32]);
    w.extend([(2 << 16) | OP_TYPE_BOOL, BOOL]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, RTA_F, FLOAT]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, BUF_F, RTA_F]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_SB_BUF_F, SC_STORAGE_BUFFER, BUF_F]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, X, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, W, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_SB_BUF_F, OUT, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_SB_F, SC_STORAGE_BUFFER, FLOAT]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_F, SC_FUNCTION, FLOAT]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, PTR_FN_U, SC_FUNCTION, UINT]);
    w.extend([(4 << 16) | OP_CONSTANT, UINT, C_N, n]);
    w.extend([(4 << 16) | OP_CONSTANT, UINT, C_U0, 0]);
    w.extend([(4 << 16) | OP_CONSTANT, UINT, C_U1, 1]);
    w.extend([(4 << 16) | OP_CONSTANT, FLOAT, C_INVN, (1.0f32 / n as f32).to_bits()]);
    w.extend([(4 << 16) | OP_CONSTANT, FLOAT, C_EPS, eps.to_bits()]);
    w.extend([(4 << 16) | OP_CONSTANT, FLOAT, C_F0, 0f32.to_bits()]);
    w.extend([(5 << 16) | OP_FUNCTION, VOID, MAIN, 0, FNTY]);
    w.extend([(2 << 16) | OP_LABEL, ENTRY]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_F, ACCVAR, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_VARIABLE, PTR_FN_U, IVAR, SC_FUNCTION]);
    w.extend([(3 << 16) | OP_STORE, ACCVAR, C_F0]);
    w.extend([(3 << 16) | OP_STORE, IVAR, C_U0]);
    w.extend([(2 << 16) | OP_BRANCH, L1HDR]);
    w.extend([(2 << 16) | OP_LABEL, L1HDR]);
    w.extend([(4 << 16) | OP_LOOP_MERGE, L1MERGE, L1CONT, 0]);
    w.extend([(2 << 16) | OP_BRANCH, L1CHK]);
    w.extend([(2 << 16) | OP_LABEL, L1CHK]);
    w.extend([(4 << 16) | OP_LOAD, UINT, II, IVAR]);
    w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, COND1, II, C_N]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, COND1, L1BODY, L1MERGE]);
    w.extend([(2 << 16) | OP_LABEL, L1BODY]);
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PX, X, C_U0, II]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, XV, PX]);
    w.extend([(5 << 16) | OP_FMUL, FLOAT, SQ, XV, XV]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, A0, ACCVAR]);
    w.extend([(5 << 16) | OP_FADD, FLOAT, A1, A0, SQ]);
    w.extend([(3 << 16) | OP_STORE, ACCVAR, A1]);
    w.extend([(2 << 16) | OP_BRANCH, L1CONT]);
    w.extend([(2 << 16) | OP_LABEL, L1CONT]);
    w.extend([(4 << 16) | OP_LOAD, UINT, I2, IVAR]);
    w.extend([(5 << 16) | OP_IADD, UINT, IN, I2, C_U1]);
    w.extend([(3 << 16) | OP_STORE, IVAR, IN]);
    w.extend([(2 << 16) | OP_BRANCH, L1HDR]);
    w.extend([(2 << 16) | OP_LABEL, L1MERGE]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, ACC, ACCVAR]);
    w.extend([(5 << 16) | OP_FMUL, FLOAT, MEANSQ, ACC, C_INVN]);
    w.extend([(5 << 16) | OP_FADD, FLOAT, MSEPS, MEANSQ, C_EPS]);
    w.extend([(6 << 16) | OP_EXT_INST, FLOAT, INV, GLSL, GLSL_INVERSE_SQRT, MSEPS]);
    w.extend([(3 << 16) | OP_STORE, IVAR, C_U0]);
    w.extend([(2 << 16) | OP_BRANCH, L2HDR]);
    w.extend([(2 << 16) | OP_LABEL, L2HDR]);
    w.extend([(4 << 16) | OP_LOOP_MERGE, L2MERGE, L2CONT, 0]);
    w.extend([(2 << 16) | OP_BRANCH, L2CHK]);
    w.extend([(2 << 16) | OP_LABEL, L2CHK]);
    w.extend([(4 << 16) | OP_LOAD, UINT, JJ, IVAR]);
    w.extend([(5 << 16) | OP_ULESS_THAN, BOOL, COND2, JJ, C_N]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, COND2, L2BODY, L2MERGE]);
    w.extend([(2 << 16) | OP_LABEL, L2BODY]);
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PX2, X, C_U0, JJ]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, XV2, PX2]);
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PW, W, C_U0, JJ]);
    w.extend([(4 << 16) | OP_LOAD, FLOAT, WV, PW]);
    w.extend([(5 << 16) | OP_FMUL, FLOAT, TT, XV2, INV]);
    w.extend([(5 << 16) | OP_FMUL, FLOAT, OO, TT, WV]);
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, PTR_SB_F, PO, OUT, C_U0, JJ]);
    w.extend([(3 << 16) | OP_STORE, PO, OO]);
    w.extend([(2 << 16) | OP_BRANCH, L2CONT]);
    w.extend([(2 << 16) | OP_LABEL, L2CONT]);
    w.extend([(4 << 16) | OP_LOAD, UINT, J2, IVAR]);
    w.extend([(5 << 16) | OP_IADD, UINT, JN, J2, C_U1]);
    w.extend([(3 << 16) | OP_STORE, IVAR, JN]);
    w.extend([(2 << 16) | OP_BRANCH, L2HDR]);
    w.extend([(2 << 16) | OP_LABEL, L2MERGE]);
    w.extend([(1 << 16) | OP_RETURN]);
    w.extend([(1 << 16) | OP_FUNCTION_END]);
    w
}

/// RMSNorm module as bytes.
pub fn rmsnorm_bytes(n: u32, eps: f32) -> Vec<u8> {
    rmsnorm_module(n, eps).iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The CPU reference for the GEMV fold: `y[r] = Σ_k W[k·M + r] · x[k]`, W column-major, same
/// accumulation order as the kernel (a plain fold over k, so fp32 results match bit-for-bit —
/// no reassociation on either side).
pub fn gemv_ref(w: &[f32], x: &[f32], m: usize, k: usize) -> Vec<f32> {
    (0..m)
        .map(|r| (0..k).fold(0f32, |acc, kk| acc + w[kk * m + r] * x[kk]))
        .collect()
}

/// **The reference the metal must match** (the `Prog.eval` / `whnfHeadTag` analog): each op's
/// meaning on two i32 words, as u32 bit patterns. Semantics follow the scalar encoders'
/// *instructions* (`Metal.Ins`: `xorRR` really XORs, `idiv` truncates toward zero, `setlt` is the
/// signed predicate), which on the select face is the wire form — not `Op.binOp`'s identity stub.
/// `AShift` masks the count to 0..31 (the test vectors stay in range; SPIR-V leaves ≥ width
/// undefined, x86 masks by 63 — the width dial, documented, not hidden).
pub fn op_ref(op: Op, a: u32, b: u32) -> u32 {
    let (ia, ib) = (a as i32, b as i32);
    match op {
        Op::TMax => ia.max(ib) as u32,
        Op::TMin => ia.min(ib) as u32,
        Op::TUnit => a,
        Op::TCmp => u32::from(ia < ib),
        Op::SXor => a ^ b,
        Op::SAnd => a & b,
        Op::SOr => a | b,
        Op::SNot => !a,
        Op::AAdd => a.wrapping_add(b),
        Op::AMul => a.wrapping_mul(b),
        Op::ADiv => ia.wrapping_div(ib) as u32,
        Op::AShift => a.wrapping_shl(b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Twelve ops, 4/4/4 across the faces, three doorways — `ISA.lean isa_is_twelve`, mirrored.
    #[test]
    fn isa_is_twelve() {
        assert_eq!(Op::ALL.len(), 12);
        for f in [OpFace::Throne, OpFace::Select, OpFace::Accum] {
            assert_eq!(Op::ALL.iter().filter(|o| o.face() == f).count(), 4, "{f:?}");
        }
        assert_eq!(Op::ALL.iter().filter(|o| o.is_doorway()).count(), 3);
    }

    /// The `#guard` idiom: known words asserted byte-for-byte against the grammar.
    #[test]
    fn known_encodings() {
        // OpIAdd: word count 5, opcode 128; %20 = %16 + %18 over %4.
        assert_eq!(
            encode_op(Op::AAdd, ID_INT, ID_RES, ID_A, ID_B),
            vec![(5 << 16) | 128, 4, 20, 16, 18]
        );
        // The throne extremum is an OpExtInst (12) into GLSL.std.450: SMax = 42.
        assert_eq!(
            encode_op(Op::TMax, ID_INT, ID_RES, ID_A, ID_B),
            vec![(7 << 16) | 12, 4, 20, 1, 42, 16, 18]
        );
        // The compare doorway is the two-instruction setlt: OpSLessThan (177) + OpSelect (169).
        let tcmp = encode_op(Op::TCmp, ID_INT, ID_RES, ID_A, ID_B);
        assert_eq!(tcmp[0] & 0xFFFF, 177);
        assert_eq!(tcmp[5] & 0xFFFF, 169);
        // The deliberate no-op.
        assert!(encode_op(Op::TUnit, ID_INT, ID_RES, ID_A, ID_B).is_empty());
        // Every other op is non-empty on this substrate too (ISA.lean's `#guard` line).
        for op in Op::ALL {
            assert!(
                op == Op::TUnit || !encode_op(op, ID_INT, ID_RES, ID_A, ID_B).is_empty(),
                "{op:?}"
            );
        }
    }

    /// The module header is well-formed and word counts are self-consistent (each instruction's
    /// declared length walks exactly to the module's end — the two-pass assembler's invariant).
    #[test]
    fn module_walks() {
        for op in Op::ALL {
            let m = spv_module(op);
            assert_eq!(m[0], SPV_MAGIC);
            assert_eq!(m[1], SPV_VERSION_1_3);
            assert_eq!(m[3], ID_BOUND);
            let mut i = 5;
            while i < m.len() {
                let wc = (m[i] >> 16) as usize;
                assert!(wc >= 1, "{op:?}: zero word count at {i}");
                i += wc;
            }
            assert_eq!(i, m.len(), "{op:?}: instruction stream misaligned");
        }
    }

    /// Every carrier's module walks (word counts consistent) at plain and split-K shapes,
    /// and the reference computes the fold.
    #[test]
    fn gemv_module_walks() {
        for carrier in [Carrier::F32, Carrier::F16, Carrier::Q8, Carrier::Q4] {
            for (m, k, l, sg) in [(64u32, 64u32, 64u32, 1u32), (8192, 8192, 256, 8)] {
                let w = gemv_module(m, k, l, sg, carrier);
                assert_eq!(w[0], SPV_MAGIC);
                let mut i = 5;
                while i < w.len() {
                    let wc = (w[i] >> 16) as usize;
                    assert!(wc >= 1);
                    i += wc;
                }
                assert_eq!(i, w.len(), "gemv({m},{k},{l},{sg},{carrier:?}) misaligned");
            }
        }
        // y[r] = Σ_k W[k·M+r]·x[k]: W = [[1,2],[3,4]] column-major = [1,3,2,4], x = [10, 100]
        // → y = [1·10 + 2·100, 3·10 + 4·100] = [210, 430].
        assert_eq!(gemv_ref(&[1., 3., 2., 4.], &[10., 100.], 2, 2), vec![210., 430.]);
    }

    /// The integer-dot module walks (word counts consistent) at plain and split-K shapes;
    /// Q8 emits one OpSUDot per word, Q4 two (the nibble split).
    #[test]
    fn dp4a_module_walks() {
        for (carrier, dots) in [(Carrier::Q8, 1), (Carrier::Q4, 2), (Carrier::Q2, 4)] {
            for (m, k, l, sg) in [(64u32, 64u32, 64u32, 1u32), (8192, 8192, 256, 8)] {
                let w = gemv_dp4a_module(m, k, l, sg, carrier);
                assert_eq!(w[0], SPV_MAGIC);
                assert_eq!(w.iter().filter(|&&x| x & 0xFFFF == OP_SUDOT).count(), dots, "{carrier:?}");
                let mut i = 5;
                while i < w.len() {
                    let wc = (w[i] >> 16) as usize;
                    assert!(wc >= 1);
                    i += wc;
                }
                assert_eq!(i, w.len(), "dp4a({m},{k},{l},{sg},{carrier:?}) misaligned");
            }
        }
    }

    /// The reference at a few pinned points (signed semantics where the opcode is signed).
    #[test]
    fn reference_points() {
        assert_eq!(op_ref(Op::AAdd, 3, 4), 7);
        assert_eq!(op_ref(Op::ADiv, (-7i32) as u32, 2), (-3i32) as u32); // trunc toward zero
        assert_eq!(op_ref(Op::TCmp, (-1i32) as u32, 0), 1); // signed less-than
        assert_eq!(op_ref(Op::TMax, (-5i32) as u32, 3), 3);
        assert_eq!(op_ref(Op::SNot, 0, 0), u32::MAX);
        assert_eq!(op_ref(Op::AShift, 1, 5), 32);
    }
}

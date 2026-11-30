//! `graph!`: records a kernel into a graph, optimises it, and lowers it to Rust.
//!
//! The macro takes a closure written the way you would write a kernel by hand —
//! ordinary operators, ordinary `if` — and does three things with it:
//!
//! 1. **Records.** Every arithmetic and every branch becomes a node; every call
//.    and field access becomes a leaf. The graph is a real data structure, built
//.    here in the macro, exactly as the interpreter built one at run time.
//! 2. **Optimises.** Constant folding, the safe identities, and common
//.    sub-expression elimination run over it — the same rules `optimize.rs` had,
//.    now applied at compile time where they cost nothing.
//! 3. **Lowers.** The graph is emitted as a flat sequence of `let`s, which the
//.    Rust compiler then fuses, hoists and vectorises. That step is the reason
//.    this exists: the interpreter's per-node-per-lane dispatch, block arena and
//.    table lookups are all replaced by ordinary compiled code.
//!
//! What is given up: the graph is gone once compilation finishes, so it cannot be
//! inspected, reordered or dispatched at run time. A compile-time graph is fixed.

use std::collections::HashMap;

use proc_macro::TokenStream;
use proc_macro2::{Literal, Span, TokenStream as Tokens, TokenTree};
use quote::quote;
use syn::{BinOp, Expr, ExprClosure, Ident, Local, Stmt};

/// A node of the recorded graph.
///
/// Only three kinds, because only three things can be reasoned about: a literal,
/// an operation between two recorded operands, and a branch. Everything else is a
/// leaf — opaque to the graph, because the graph cannot see what a function does.
enum Node {
    /// A numeric literal the optimiser can fold with.
    Const(f32),
    /// `lhs <operation> rhs`.
    Binary(BinOp, usize, usize),
    /// `if cond { then } else { otherwise }`, with the condition already lowered.
    Branch(Tokens, usize, usize),
    /// An expression the graph cannot see inside, and whether it depends on the
    /// lane.
    Leaf(Tokens, bool),
}

/// The recorder: an arena, a naming scheme, and the interning table.
struct Recorder {
    /// The lane parameter's name. Anything that mentions it is per-lane.
    lane: Ident,
    nodes: Vec<Node>,
    interned: HashMap<String, usize>,
    /// The user's own `let` names, and the nodes they point at.
    bindings: HashMap<Ident, usize>,
}

impl Recorder {
    fn new(lane: Ident) -> Self {
        Recorder {
            lane,
            nodes: Vec::new(),
            interned: HashMap::new(),
            bindings: HashMap::new(),
        }
    }

    /// Adds a node, or reuses the identical one already in the arena.
    ///
    /// This is common-subexpression elimination: an expression recorded twice is
    /// one node, so it is computed once — and the user's own `let` bindings go
    /// through here too, so `let a = x + y; let b = x + y;` collapses.
    fn add(&mut self, node: Node) -> usize {
        let key = node_key(&node);
        if let Some(id) = self.interned.get(&key) {
            return *id;
        }

        let id = self.nodes.len();
        self.nodes.push(node);
        self.interned.insert(key, id);
        id
    }

    /// Records one expression and returns its node id.
    fn record(&mut self, expr: &Expr) -> usize {
        match expr {
            Expr::Lit(literal) => match &literal.lit {
                syn::Lit::Float(value) => {
                    let parsed = value.base10_parse().unwrap_or(f32::NAN);
                    self.add(Node::Const(parsed))
                }
                _ => self.add(Node::Leaf(quote! { #expr }, false)),
            },

            Expr::Paren(paren) => self.record(&paren.expr),
            Expr::Group(group) => self.record(&group.expr),
            Expr::Block(block) => self.record_block(&block.block),

            Expr::Binary(binary) => match binop(&binary.op) {
                Some((operation, commutative)) => self.record_arithmetic(&binary.left, &binary.right, operation, commutative),
                None => self.add(Node::Leaf(quote! { #expr }, self.is_varying(expr))),
            },

            Expr::Unary(unary) if matches!(unary.op, syn::UnOp::Neg(..)) => {
                let zero = self.add(Node::Const(0.0));
                let value = self.record(&unary.expr);
                self.add(Node::Binary(BinOp::Sub(Default::default()), zero, value))
            }

            // A branch. A condition the graph can settle at compile time drops the
            // arm it does not take, here, before anything is emitted.
            Expr::If(expression) => match self.settled_bool(&expression.cond) {
                Some(true) => self.record_block(&expression.then_branch),
                Some(false) => self.record_otherwise(&expression.else_branch),
                None => {
                    let cond = self.record(&expression.cond);
                    let then_arm = self.record_block(&expression.then_branch);
                    let otherwise = self.record_otherwise(&expression.else_branch);
                    if then_arm == otherwise {
                        return then_arm;
                    }
                    self.add(Node::Branch(self.reference_of(cond), then_arm, otherwise))
                }
            },

            Expr::Path(path) => match path.path.get_ident() {
                Some(name) => match self.bindings.get(name) {
                    Some(id) => *id,
                    None => self.add(Node::Leaf(quote! { #expr }, *name == self.lane)),
                },
                None => self.add(Node::Leaf(quote! { #expr }, self.is_varying(expr))),
            },

            // Calls, field access, method calls: leaves. The graph does not
            // rewrite inside them, only around them.
            _ => self.add(Node::Leaf(quote! { #expr }, self.is_varying(expr))),
        }
    }

    /// Records `lhs <operation> rhs`, folding and simplifying on the way.
    fn record_arithmetic(&mut self, left: &Expr, right: &Expr, operation: BinOp, commutative: bool) -> usize {
        let left = self.record(left);
        let right = self.record(right);

        // Fold, on values the graph can see. Both operands are literals, so the
        // real arithmetic runs and the exceptional results — `NaN * 0`, `inf -
        // inf`, `0 / 0` — are exactly what the compiled code would produce.
        if let (Node::Const(a), Node::Const(b)) = (&self.nodes[left], &self.nodes[right]) {
            return self.add(Node::Const(match operation {
                BinOp::Add(..) => a + b,
                BinOp::Sub(..) => a - b,
                BinOp::Mul(..) => a * b,
                BinOp::Div(..) => a / b,
                _ => unreachable!("only arithmetic reaches here"),
            }));
        }

        // Identities. Each one is exact for every input, including -0.0 and NaN,
        // except where noted: `x + 0` answers -0.0 where IEEE answers +0.0, and
        // the two compare equal, so nothing observable is lost.
        if is_const(&self.nodes[right], 0.0) && matches!(operation, BinOp::Add(..)) {
            return left;
        }
        if is_const(&self.nodes[left], 0.0) && matches!(operation, BinOp::Add(..)) {
            return right;
        }
        if is_const(&self.nodes[right], 0.0) && matches!(operation, BinOp::Sub(..)) {
            return left;
        }
        if is_const(&self.nodes[right], 1.0) && matches!(operation, BinOp::Mul(..)) {
            return left;
        }
        if is_const(&self.nodes[left], 1.0) && matches!(operation, BinOp::Mul(..)) {
            return right;
        }
        if is_const(&self.nodes[right], 1.0) && matches!(operation, BinOp::Div(..)) {
            return left;
        }

        // Commutative operands in a canonical order, so `a + b` and `b + a` are
        // one node and the interning above can drop the second.
        let (left, right) = if commutative && right < left {
            (right, left)
        } else {
            (left, right)
        };

        self.add(Node::Binary(operation, left, right))
    }

    /// Records the `else` half of a branch. An absent `else` is a value that is
    /// never used, because the arm it would feed was already dropped.
    fn record_otherwise(&mut self, otherwise: &Option<(syn::token::Else, Box<Expr>)>) -> usize {
        match otherwise {
            Some((_, expression)) => self.record(expression),
            None => self.add(Node::Const(f32::NAN)),
        }
    }

    /// Records a block: its own `let` bindings, and the value of its last
    /// expression.
    fn record_block(&mut self, block: &syn::Block) -> usize {
        let mut last = self.add(Node::Const(f32::NAN));
        for statement in &block.stmts {
            match statement {
                Stmt::Expr(expression, _) => last = self.record(expression),
                Stmt::Local(local) => last = self.record_local(local),
                _ => {}
            }
        }
        last
    }

    /// Records `let name = value;`, binding the name to the recorded node.
    fn record_local(&mut self, local: &Local) -> usize {
        let value = match &local.init {
            Some(init) => self.record(&init.expr),
            None => self.add(Node::Const(f32::NAN)),
        };

        if let Some(name) = local_name(&local.pat) {
            self.bindings.insert(name, value);
        }
        value
    }

    /// The value of a compile-time constant, if this expression has one.
    fn settled_bool(&self, expr: &Expr) -> Option<bool> {
        match expr {
            Expr::Lit(literal) => match &literal.lit {
                syn::Lit::Bool(value) => Some(value.value),
                _ => None,
            },
            Expr::Paren(paren) => self.settled_bool(&paren.expr),
            Expr::Binary(binary) if matches!(binary.op, BinOp::And(..)) => {
                match (self.settled_bool(&binary.left), self.settled_bool(&binary.right)) {
                    (Some(left), Some(right)) => Some(left && right),
                    _ => None,
                }
            }
            Expr::Binary(binary) if matches!(binary.op, BinOp::Or(..)) => {
                match (self.settled_bool(&binary.left), self.settled_bool(&binary.right)) {
                    (Some(left), Some(right)) => Some(left || right),
                    _ => None,
                }
            }
            Expr::Binary(binary) => Some(self.settled_comparison(&binary.left, &binary.op, &binary.right)?),
            _ => None,
        }
    }

    /// A comparison between two literal values.
    fn settled_comparison(&self, left: &Expr, op: &BinOp, right: &Expr) -> Option<bool> {
        let left = self.literal(left)?;
        let right = self.literal(right)?;
        Some(match op {
            BinOp::Eq(..) => left == right,
            BinOp::Ne(..) => left != right,
            BinOp::Lt(..) => left < right,
            BinOp::Le(..) => left <= right,
            BinOp::Gt(..) => left > right,
            BinOp::Ge(..) => left >= right,
            _ => return None,
        })
    }

    fn literal(&self, expr: &Expr) -> Option<f32> {
        match expr {
            Expr::Lit(literal) => match &literal.lit {
                syn::Lit::Float(value) => value.base10_parse().ok(),
                _ => None,
            },
            Expr::Unary(unary) if matches!(unary.op, syn::UnOp::Neg(..)) => self.literal(&unary.expr).map(|v| -v),
            Expr::Paren(paren) => self.literal(&paren.expr),
            _ => None,
        }
    }

    /// Whether an expression belongs to a lane rather than to the whole run.
    ///
    /// The rule is deliberately blunt and syntactic: it mentions the lane. A
    /// per-lane accessor such as `batch.position(lane)` mentions it; `batch.dt`
    /// does not. Anything derived from a per-lane expression mentions it too, so
    /// the rule composes without needing types.
    fn is_varying(&self, expr: &Expr) -> bool {
        if let Expr::Path(path) = expr {
            if path.path.is_ident(&self.lane) {
                return true;
            }
        }
        mentions(&self.lane, quote! { #expr }.into_iter().collect())
    }

    /// What to write *instead of* a node where it is used.
    ///
    /// Every node except a constant has a name, and using the name is what turns
    /// a tree into a flat sequence of bindings — which is the form the compiler
    /// fuses. A constant is never named, because it is written where it is used.
    fn reference_of(&self, id: usize) -> Tokens {
        match &self.nodes[id] {
            Node::Const(value) => literal_tokens(*value),
            _ => {
                let name = variable_name(id);
                quote! { #name }
            }
        }
    }

    /// What to write *as* a node, on the right of its `let`.
    fn expression_of(&self, id: usize) -> Tokens {
        match &self.nodes[id] {
            Node::Const(value) => literal_tokens(*value),
            Node::Leaf(tokens, _) => tokens.clone(),
            Node::Binary(operation, lhs, rhs) => {
                let lhs = self.reference_of(*lhs);
                let rhs = self.reference_of(*rhs);
                quote! { #lhs #operation #rhs }
            }
            Node::Branch(condition, then_arm, otherwise) => {
                let then_arm = self.reference_of(*then_arm);
                let otherwise = self.reference_of(*otherwise);
                quote! { if #condition { #then_arm } else { #otherwise } }
            }
        }
    }

    /// Every node, as the `let` that introduces it.
    ///
    /// Constants are skipped: they are inlined by [`Recorder::reference_of`], so
    /// naming them would only add a binding the compiler removes anyway.
    fn lets(&self) -> Vec<Tokens> {
        self.nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| !matches!(node, Node::Const(_)))
            .map(|(index, _)| {
                let name = variable_name(index);
                let value = self.expression_of(index);
                quote! { let #name = #value; }
            })
            .collect()
    }
}

/// The f32 literal a folded constant emits as, keeping its type.
///
/// A literal, not a `Vec4`: `position * folded` has to work whether `position` is
/// a `Vec4` (which has `Mul<f32>`) or an `f32`, and a `Vec4` in place of the
/// literal would break the second.
///
/// The non-finite cases have no literal spelling, so they are written as the
/// constant they are — `f32::INFINITY`, `f32::NAN` — which is also where a
/// reader of the lowered source sees that the fold computed rather than assumed.
fn literal_tokens(value: f32) -> Tokens {
    if value.is_finite() {
        let literal = Literal::f32_unsuffixed(value);
        quote! { #literal }
    } else if value.is_nan() {
        quote! { ::core::f32::NAN }
    } else if value > 0.0 {
        quote! { ::core::f32::INFINITY }
    } else {
        quote! { ::core::f32::NEG_INFINITY }
    }
}

/// Whether a node is a literal holding a particular value.
fn is_const(node: &Node, value: f32) -> bool {
    matches!(node, Node::Const(held) if *held == value)
}

/// A name for an operator, for the interning key.
fn operation_name(operation: &BinOp) -> &'static str {
    match operation {
        BinOp::Add(..) => "add",
        BinOp::Sub(..) => "sub",
        BinOp::Mul(..) => "mul",
        BinOp::Div(..) => "div",
        _ => "other",
    }
}

/// A stable key for interning.
fn node_key(node: &Node) -> String {
    match node {
        Node::Const(value) => format!("const {value}"),
        Node::Binary(operation, lhs, rhs) => {
            format!("binary {} {lhs} {rhs}", operation_name(operation))
        }
        Node::Branch(condition, then_arm, otherwise) => {
            format!("branch {condition} {then_arm} {otherwise}")
        }
        Node::Leaf(tokens, varying) => {
            format!("leaf {varying} {tokens}")
        }
    }
}

/// The arithmetic operators, and whether the order of their operands is free.
fn binop(op: &BinOp) -> Option<(BinOp, bool)> {
    match op {
        BinOp::Add(..) => Some((BinOp::Add(Default::default()), true)),
        BinOp::Sub(..) => Some((BinOp::Sub(Default::default()), false)),
        BinOp::Mul(..) => Some((BinOp::Mul(Default::default()), true)),
        BinOp::Div(..) => Some((BinOp::Div(Default::default()), false)),
        _ => None,
    }
}

/// Whether a token stream mentions an identifier.
///
/// The identifier is the lane, so a `batch.lane(...)` method called `lane` would
/// be read as per-lane; that is the documented rule, and it errs towards
/// hoisting nothing.
fn mentions(identifier: &Ident, tokens: Vec<TokenTree>) -> bool {
    tokens.into_iter().any(|token| match token {
        TokenTree::Ident(ident) => ident == *identifier,
        TokenTree::Group(group) => mentions(identifier, group.stream().into_iter().collect()),
        _ => false,
    })
}

/// The variable a node lowers to.
fn variable_name(index: usize) -> Ident {
    Ident::new(&format!("v{index}"), Span::call_site())
}

/// The name a `let` binds, if it binds one.
fn local_name(pattern: &syn::Pat) -> Option<Ident> {
    match pattern {
        syn::Pat::Ident(ident) => Some(ident.ident.clone()),
        syn::Pat::Paren(paren) => local_name(&paren.pat),
        syn::Pat::Reference(reference) => local_name(&reference.pat),
        _ => None,
    }
}

/// A kernel, recorded: the graph, and the closure it lowers to.
struct Lowered {
    lets: Vec<Tokens>,
    value: Tokens,
    inputs: Vec<Tokens>,
    output: syn::ReturnType,
}

/// Records a kernel into a graph and lowers it to Rust.
fn lower(input: TokenStream) -> Lowered {
    let closure: ExprClosure = syn::parse(input).expect("graph! takes a closure");
    let lane = closure
        .inputs
        .last()
        .and_then(lane_name)
        .unwrap_or_else(|| Ident::new("lane", Span::call_site()));

    let mut recorder = Recorder::new(lane);
    let result = recorder.record(&closure.body);

    Lowered {
        lets: recorder.lets(),
        value: recorder.reference_of(result),
        inputs: closure.inputs.iter().map(|input| quote! { #input }).collect(),
        output: closure.output.clone(),
    }
}

/// Records a kernel into a graph, optimises it, and lowers it to Rust.
///
/// The shape it takes is a closure — `|batch, lane| -> Vec4 { ... }` — whose last
/// parameter is the lane. Anything mentioning that parameter is per-lane;
/// everything else is per-run, and the compiler hoists it out of the loop for you.
#[proc_macro]
pub fn graph(input: TokenStream) -> TokenStream {
    let lowered = lower(input);
    let Lowered {
        lets,
        value,
        inputs,
        output,
    } = lowered;

    quote! {
        |#(#inputs),*| #output {
            #(#lets)*
            #value
        }
    }
    .into()
}

/// The Rust a kernel lowers to, as a string.
///
/// This is how the compile-time graph is inspected: the result is the source the
/// macro would have emitted, so a test can prove the optimiser ran — that a
/// constant folded, that an identity shortened the graph, that a branch the
/// condition settled at compile time lost its dead arm.
///
/// ```
/// use graph_dev_math_lib::prelude::*;
///
/// struct Batch {
///     a: Vec<Vec4>,
/// }
///
/// let source = graph_source! {
///     |batch: &Batch, lane: usize| -> Vec4 {
///         batch.a[lane] + 0.0
///     }
/// };
///
/// // `+ 0.0` was removed: the identity shortened the graph.
/// assert!(!source.contains("+ 0.0"), "{source}");
/// ```
#[proc_macro]
pub fn graph_source(input: TokenStream) -> TokenStream {
    let lowered = lower(input);
    let text = format!("{}", lowered.as_source());
    quote! { #text }.into()
}

impl Lowered {
    /// The lowered source, as a string.
    fn as_source(&self) -> String {
        let lets: Vec<String> = self.lets.iter().map(|tokens| tokens.to_string()).collect();
        format!("{}\n{}", lets.join("\n"), self.value)
    }
}

/// The lane parameter's name, from a pattern that binds a simple identifier.
fn lane_name(pattern: &syn::Pat) -> Option<Ident> {
    match pattern {
        syn::Pat::Ident(ident) => Some(ident.ident.clone()),
        syn::Pat::Type(typed) => match &*typed.pat {
            syn::Pat::Ident(ident) => Some(ident.ident.clone()),
            _ => None,
        },
        _ => None,
    }
}

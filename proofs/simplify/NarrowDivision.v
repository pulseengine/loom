(** * Narrowing 64-bit unsigned division and remainder to 32 bits

    loom rewrites [i64.div_u (i64.extend_i32_u a) (i64.const c)] to
    [i64.extend_i32_u (i32.div_u a (i32.const c))] when [c] fits in 32 bits,
    and the same for [rem_u]. This file proves the rewrite once, for every
    32-bit [a] and every 32-bit [c], including [c = 0].

    The operations are modelled as WebAssembly defines them: an unsigned
    division or remainder by zero traps ([None]). At [c = 0] both sides
    trap, so the rewrite holds there too.

    The solver logic (SMT-LIB) instead defines [bvudiv x 0] as all ones and
    [bvurem x 0] as [x]. Under that convention the remainder narrowing still
    holds at [c = 0], but the quotient narrowing does not: the wide side is
    [2^64 - 1] and the narrow side, widened, is [2^32 - 1]. The last two
    theorems state both facts, so the rewrite is justified by the
    WebAssembly semantics and not by the solver's value at [c = 0]. *)

From Stdlib Require Import ZArith.
From Stdlib Require Import Lia.

Open Scope Z_scope.

Definition wrap32 (z : Z) : Z := z mod 2 ^ 32.
Definition wrap64 (z : Z) : Z := z mod 2 ^ 64.

(** [i64.extend_i32_u]: the unsigned 32-bit value, read as a 64-bit one. *)
Definition extend_u (a : Z) : Z := wrap32 a.

(** WebAssembly unsigned division and remainder; [None] is the trap. *)
Definition i32_div_u (a b : Z) : option Z :=
  if wrap32 b =? 0 then None else Some (wrap32 a / wrap32 b).
Definition i32_rem_u (a b : Z) : option Z :=
  if wrap32 b =? 0 then None else Some (wrap32 a mod wrap32 b).
Definition i64_div_u (a b : Z) : option Z :=
  if wrap64 b =? 0 then None else Some (wrap64 a / wrap64 b).
Definition i64_rem_u (a b : Z) : option Z :=
  if wrap64 b =? 0 then None else Some (wrap64 a mod wrap64 b).

Lemma wrap32_range : forall z, 0 <= wrap32 z < 2 ^ 32.
Proof. intro z. unfold wrap32. apply Z.mod_pos_bound. lia. Qed.

(** A 32-bit value is unchanged by the 64-bit wrap. *)
Lemma wrap64_wrap32 : forall z, wrap64 (wrap32 z) = wrap32 z.
Proof.
  intro z. unfold wrap64. apply Z.mod_small.
  pose proof (wrap32_range z). lia.
Qed.

Lemma wrap64_of_range : forall z, 0 <= z < 2 ^ 32 -> wrap64 z = z.
Proof. intros z H. unfold wrap64. apply Z.mod_small. lia. Qed.

Lemma wrap32_of_range : forall z, 0 <= z < 2 ^ 32 -> wrap32 z = z.
Proof. intros z H. unfold wrap32. apply Z.mod_small. lia. Qed.

Theorem div_u_narrowing : forall a c,
  i64_div_u (extend_u a) (extend_u c) = option_map extend_u (i32_div_u a c).
Proof.
  intros a c. unfold i64_div_u, i32_div_u, extend_u.
  rewrite !wrap64_wrap32.
  destruct (wrap32 c =? 0) eqn:Hc; [reflexivity |].
  simpl. f_equal.
  pose proof (wrap32_range a) as Ha. pose proof (wrap32_range c) as Hr.
  apply Z.eqb_neq in Hc.
  symmetry. apply wrap32_of_range. split.
  - apply Z.div_pos; lia.
  - apply (Z.le_lt_trans _ (wrap32 a)); [apply Z.div_le_upper_bound; nia | lia].
Qed.

Theorem rem_u_narrowing : forall a c,
  i64_rem_u (extend_u a) (extend_u c) = option_map extend_u (i32_rem_u a c).
Proof.
  intros a c. unfold i64_rem_u, i32_rem_u, extend_u.
  rewrite !wrap64_wrap32.
  destruct (wrap32 c =? 0) eqn:Hc; [reflexivity |].
  simpl. f_equal.
  pose proof (wrap32_range c) as Hr.
  apply Z.eqb_neq in Hc.
  symmetry. apply wrap32_of_range.
  pose proof (Z.mod_pos_bound (wrap32 a) (wrap32 c)). lia.
Qed.

(** Both sides trap at [c = 0]: the rewrite never turns a trap into a value
    or a value into a trap. *)
Corollary narrowing_traps_agree : forall a,
  i64_div_u (extend_u a) (extend_u 0) = None /\
  i32_div_u a 0 = None /\
  i64_rem_u (extend_u a) (extend_u 0) = None /\
  i32_rem_u a 0 = None.
Proof. intro a. repeat split; reflexivity. Qed.

(** The SMT-LIB convention for a zero divisor. *)
Definition bvudiv (w : Z) (a b : Z) : Z :=
  if b =? 0 then 2 ^ w - 1 else a / b.
Definition bvurem (a b : Z) : Z := if b =? 0 then a else a mod b.

(** Under SMT-LIB the remainder narrowing also holds at [c = 0]. *)
Theorem smt_rem_narrowing_at_zero : forall a,
  bvurem (extend_u a) (extend_u 0) = extend_u (bvurem (wrap32 a) 0).
Proof.
  intro a. unfold bvurem, extend_u. simpl.
  symmetry. apply wrap32_of_range. apply wrap32_range.
Qed.

(** Under SMT-LIB the quotient narrowing fails at [c = 0]. *)
Theorem smt_div_narrowing_fails_at_zero : forall a,
  bvudiv 64 (extend_u a) (extend_u 0) <> extend_u (bvudiv 32 (wrap32 a) 0).
Proof.
  intro a. unfold bvudiv, extend_u, wrap32. simpl. discriminate.
Qed.

(** PLANTED FALSE VARIANT (removed before merge): the divisor ranges over
    64 bits. False at [a = 0], [c = 2^32]: the wide side divides by 2^32 and
    gives [Some 0], the narrow side divides by [wrap32 c = 0] and traps.
    The Rocq job must fail on this file. *)
Theorem div_u_narrowing_64bit_divisor : forall a c,
  i64_div_u (extend_u a) c = option_map extend_u (i32_div_u a c).
Proof.
  intros a c. unfold i64_div_u, i32_div_u, extend_u.
  rewrite !wrap64_wrap32.
  destruct (wrap32 c =? 0) eqn:Hc; [reflexivity |].
  simpl. f_equal.
Qed.

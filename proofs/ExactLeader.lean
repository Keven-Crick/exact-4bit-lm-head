/-!
# ExactLeader.lean — Proof-Carrying Certified 4-Bit Exact LM-Head Screening Kernels

Formal Lean 4 verification artifact for Certified 4-Bit Exact LM-Head Screening
(Keven Crick's Certified 4-Bit Exact LM-Head paper & Apache-2.0 repository).

This file is completely self-contained, depends **only on Lean 4 `Init`** (no Mathlib,
minimal trusted code base), contains **zero `sorry`** and **zero custom axioms**, and
machine-checks:

1. **Theorem 1** — Safe Exact-Leader Threshold `T = max (max_i L i) (s j)`, global
   maximizer survival, deterministic lowest-index tie-preservation, survivor-set
   dominance over `T_0 = max_i L i`, and executable proof-carrying kernel soundness.
2. **Theorem 2** — Equal-Radius Exact-Leader Margin Formula (`m j - m i > R + e_j` vs.
   `2 * R`), exact threshold range `[0, 2 * R]`, tightness witnesses, and dominance.
3. **Theorem 3** — Lossless 4-Bit Bit-Plane Split (`q + 128 = 16 * h + l`), centered
   residual bound `|2 * l - 15| <= 15`, exact `Peel-k` coordinate decomposition with
   strict residual-set bound tightening, and integer/DP4A joint weight+activation
   error enclosure (exact identity, triangle inequality, L1, and L1+Cauchy-Schwarz).
4. **Theorem 4** — Constrained Grammar-Mask Exactness (masked threshold soundness,
   masked maximizer survival, deterministic lowest-index tie-preservation over `M`,
   and executable masked certified kernel exactness).
5. **End-to-End Corollary** — Composition of 4-bit bit-plane / Peel-k / DP4A bounds
   with grammar-masked exact-leader screening.
-/

namespace ExactLeader

/-! ## Section 1: Core Constructive Primitives over `Int` and `Fin n` -/

/-- Integer absolute value as an `Int` (unfolds cleanly for `omega`). -/
def iabs (x : Int) : Int :=
  if 0 ≤ x then x else -x

theorem iabs_nonneg (x : Int) : 0 ≤ iabs x := by
  unfold iabs; split <;> omega

theorem le_iabs_self (x : Int) : x ≤ iabs x := by
  unfold iabs; split <;> omega

theorem neg_le_iabs_self (x : Int) : -x ≤ iabs x := by
  unfold iabs; split <;> omega

theorem iabs_le_iff (x b : Int) : iabs x ≤ b ↔ -b ≤ x ∧ x ≤ b := by
  unfold iabs; split <;> omega

theorem iabs_add_le (x y : Int) : iabs (x + y) ≤ iabs x + iabs y := by
  unfold iabs; split <;> split <;> split <;> omega

theorem iabs_neg (x : Int) : iabs (-x) = iabs x := by
  unfold iabs; split <;> split <;> omega

theorem iabs_zero : iabs 0 = 0 := rfl

theorem iabs_pos_of_ne_zero {x : Int} (hx : x ≠ 0) : 0 < iabs x := by
  unfold iabs; split <;> omega

theorem int_mul_self_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by omega
    rw [← Int.neg_mul_neg x x]
    exact Int.mul_nonneg hnx hnx

theorem iabs_mul (x y : Int) : iabs (x * y) = iabs x * iabs y := by
  unfold iabs
  by_cases hx : 0 ≤ x <;> by_cases hy : 0 ≤ y
  · have hxy : 0 ≤ x * y := Int.mul_nonneg hx hy
    simp [hx, hy, hxy]
  · by_cases hz : x = 0
    · subst hz; simp
    · have hlt : ¬ (0 ≤ x * y) := by
        have hneg : x * y < 0 := Int.mul_neg_of_pos_of_neg (by omega) (by omega)
        omega
      simp [hx, hy, hlt, Int.mul_neg]
  · by_cases hz : y = 0
    · subst hz; simp
    · have hlt : ¬ (0 ≤ x * y) := by
        have hneg : x * y < 0 := Int.mul_neg_of_neg_of_pos (by omega) (by omega)
        omega
      simp [hx, hy, hlt, Int.neg_mul]
  · have hnx : 0 ≤ -x := by omega
    have hny : 0 ≤ -y := by omega
    have hxy : 0 ≤ x * y := by
      rw [← Int.neg_mul_neg x y]
      exact Int.mul_nonneg hnx hny
    simp [hx, hy, hxy, Int.neg_mul_neg]

theorem iabs_sq (x : Int) : iabs x * iabs x = x * x := by
  unfold iabs
  split
  · rfl
  · exact Int.neg_mul_neg x x

theorem iabs_le_of_sq_le {a b : Int} (hb : 0 ≤ b) (hsq : a * a ≤ b * b) : iabs a ≤ b := by
  have ha : 0 ≤ iabs a := iabs_nonneg a
  rw [← iabs_sq a] at hsq
  by_cases hle : iabs a ≤ b
  · exact hle
  · have hgt : b < iabs a := by omega
    have h1 : b * b ≤ b * iabs a := Int.mul_le_mul_of_nonneg_left (by omega) hb
    have h2 : b * iabs a < iabs a * iabs a := Int.mul_lt_mul_of_pos_right hgt (by omega)
    omega

/-- Finite sum over `Fin n`. -/
def finSum : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem finSum_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h ⟨n, Nat.lt_succ_self n⟩]

theorem finSum_zero {n : Nat} : finSum (fun _ : Fin n => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [finSum, ih]

theorem finSum_add {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem finSum_sub {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem finSum_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), Int.mul_add]

theorem finSum_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), Int.add_mul]

theorem finSum_nonneg {n : Nat} {f : Fin n → Int} (h : ∀ i, 0 ≤ f i) :
    0 ≤ finSum f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    have h1 := ih (fun i => h i.castSucc)
    have h2 := h ⟨n, Nat.lt_succ_self n⟩
    omega

theorem finSum_le_finSum {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i ≤ g i) :
    finSum f ≤ finSum g := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    have h1 := ih (fun i => h i.castSucc)
    have h2 := h ⟨n, Nat.lt_succ_self n⟩
    omega

theorem finSum_lt_finSum {n : Nat} {f g : Fin n → Int}
    (hle : ∀ i, f i ≤ g i) (hlt : ∃ k, f k < g k) :
    finSum f < finSum g := by
  induction n with
  | zero =>
    rcases hlt with ⟨k, _⟩
    exact Fin.elim0 k
  | succ n ih =>
    simp only [finSum]
    rcases hlt with ⟨k, hk⟩
    by_cases hlast : k.val = n
    · have hk_eq : k = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hlast
      rw [hk_eq] at hk
      have h1 := finSum_le_finSum (fun i : Fin n => hle i.castSucc)
      omega
    · have hk_lt : k.val < n := by omega
      have hcast : (⟨k.val, hk_lt⟩ : Fin n).castSucc = k := Fin.ext rfl
      have h1 := ih (fun i => hle i.castSucc) ⟨⟨k.val, hk_lt⟩, by rw [hcast]; exact hk⟩
      have h2 := hle ⟨n, Nat.lt_succ_self n⟩
      omega

theorem iabs_finSum_le {n : Nat} (f : Fin n → Int) :
    iabs (finSum f) ≤ finSum (fun i => iabs (f i)) := by
  induction n with
  | zero => simp [finSum, iabs]
  | succ n ih =>
    simp only [finSum]
    have htri := iabs_add_le (finSum (fun i : Fin n => f i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩)
    have h1 := ih (fun i => f i.castSucc)
    omega

theorem finSum_const {n : Nat} (c : Int) :
    finSum (fun _ : Fin n => c) = (n : Int) * c := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [ih]
    have hcast : ((n + 1 : Nat) : Int) = (n : Int) + 1 := by omega
    rw [hcast, Int.add_mul, Int.one_mul]

theorem finSum_eq_zero_of_nonneg {n : Nat} {f : Fin n → Int}
    (hnn : ∀ i, 0 ≤ f i) (hsum : finSum f = 0) : ∀ i, f i = 0 := by
  induction n with
  | zero => intro i; exact Fin.elim0 i
  | succ n ih =>
    simp only [finSum] at hsum
    have h1 : 0 ≤ finSum (fun i : Fin n => f i.castSucc) := finSum_nonneg (fun i => hnn i.castSucc)
    have h2 : 0 ≤ f ⟨n, Nat.lt_succ_self n⟩ := hnn ⟨n, Nat.lt_succ_self n⟩
    have hprev : finSum (fun i : Fin n => f i.castSucc) = 0 := by omega
    have hlast : f ⟨n, Nat.lt_succ_self n⟩ = 0 := by omega
    intro i
    by_cases hi : i.val = n
    · have : i = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hi
      rw [this]; exact hlast
    · have hlt : i.val < n := by omega
      have hcast : (⟨i.val, hlt⟩ : Fin n).castSucc = i := Fin.ext rfl
      rw [← hcast]
      exact ih (fun k => hnn k.castSucc) hprev ⟨i.val, hlt⟩

/-- Inner product, L1 norm, and squared L2 norm over `Fin d → Int`. -/
def dot {d : Nat} (w x : Fin d → Int) : Int :=
  finSum (fun c => w c * x c)

def l1Norm {d : Nat} (x : Fin d → Int) : Int :=
  finSum (fun c => iabs (x c))

def l2NormSq {d : Nat} (x : Fin d → Int) : Int :=
  finSum (fun c => x c * x c)

theorem l1Norm_nonneg {d : Nat} (x : Fin d → Int) : 0 ≤ l1Norm x :=
  finSum_nonneg (fun c => iabs_nonneg (x c))

theorem l2NormSq_nonneg {d : Nat} (x : Fin d → Int) : 0 ≤ l2NormSq x :=
  finSum_nonneg (fun c => int_mul_self_nonneg (x c))

/-- Exact integer Cauchy-Schwarz inequality (purely algebraic, zero reals, zero custom axioms). -/
theorem cauchy_schwarz_int {d : Nat} (u v : Fin d → Int) :
    dot u v * dot u v ≤ l2NormSq u * l2NormSq v := by
  let A := l2NormSq u
  let B := dot u v
  let C := l2NormSq v
  change B * B ≤ A * C
  have hA : 0 ≤ A := l2NormSq_nonneg u
  by_cases hA0 : A = 0
  · have hu0 : ∀ c, u c = 0 := by
      have hsq0 : ∀ c, u c * u c = 0 :=
        finSum_eq_zero_of_nonneg (fun c => int_mul_self_nonneg (u c)) hA0
      intro c
      rcases Int.mul_eq_zero.mp (hsq0 c) with h | h <;> exact h
    have hB0 : B = 0 := by
      change finSum (fun c => u c * v c) = 0
      rw [finSum_congr (fun c => by rw [hu0 c, Int.zero_mul])]
      exact finSum_zero
    rw [hA0, hB0]
    simp
  · have hApos : 0 < A := by omega
    have hquad : 0 ≤ finSum (fun c => (A * v c - B * u c) * (A * v c - B * u c)) :=
      finSum_nonneg (fun c => int_mul_self_nonneg _)
    have hexpand :
        finSum (fun c => (A * v c - B * u c) * (A * v c - B * u c)) =
          A * (A * C - B * B) := by
      have hpt : ∀ c, (A * v c - B * u c) * (A * v c - B * u c) =
          (A * A) * (v c * v c) - (2 * A * B) * (u c * v c) + (B * B) * (u c * u c) := by
        intro c
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
        have t1 : A * v c * (A * v c) = A * A * (v c * v c) := by
          rw [Int.mul_assoc, ← Int.mul_assoc (v c), Int.mul_comm (v c) A, Int.mul_assoc, Int.mul_assoc]
        have t2 : B * u c * (B * u c) = B * B * (u c * u c) := by
          rw [Int.mul_assoc, ← Int.mul_assoc (u c), Int.mul_comm (u c) B, Int.mul_assoc, Int.mul_assoc]
        have t3 : A * v c * (B * u c) = A * B * (u c * v c) := by
          rw [Int.mul_assoc, ← Int.mul_assoc (v c), Int.mul_comm (v c) B, Int.mul_assoc,
              Int.mul_comm (v c) (u c), ← Int.mul_assoc]
        have t4 : B * u c * (A * v c) = A * B * (u c * v c) := by
          rw [Int.mul_assoc B, ← Int.mul_assoc (u c), Int.mul_comm (u c) A,
              Int.mul_assoc A (u c) (v c), ← Int.mul_assoc B A, Int.mul_comm B A]
        rw [t1, t2, t3, t4]
        have h2 : 2 * A * B * (u c * v c) = A * B * (u c * v c) + A * B * (u c * v c) := by
          rw [Int.mul_assoc 2, Int.two_mul, Int.add_mul]
        omega
      rw [finSum_congr hpt, finSum_add, finSum_sub,
          finSum_mul_left, finSum_mul_left, finSum_mul_left]
      change A * A * C - 2 * A * B * B + B * B * A = A * (A * C - B * B)
      rw [Int.mul_sub, Int.mul_assoc A A C]
      have hcomm1 : B * B * A = A * (B * B) := Int.mul_comm (B * B) A
      have hcomm2 : 2 * A * B * B = A * (B * B) + A * (B * B) := by
        rw [Int.mul_assoc 2, Int.two_mul, Int.add_mul, Int.mul_assoc A B B]
      omega
    rw [hexpand] at hquad
    by_cases hle : B * B ≤ A * C
    · exact hle
    · have hneg : A * C - B * B < 0 := by omega
      have hprod_neg : A * (A * C - B * B) < 0 := Int.mul_neg_of_pos_of_neg hApos hneg
      omega

/-- Count of indices in `Fin n` satisfying a decidable predicate `P`. -/
def finCount : {n : Nat} → (P : Fin n → Prop) → [DecidablePred P] → Nat
  | 0, _, _ => 0
  | n + 1, P, _ =>
    finCount (fun i : Fin n => P i.castSucc) + (if P ⟨n, Nat.lt_succ_self n⟩ then 1 else 0)

theorem finCount_mono {n : Nat} (P Q : Fin n → Prop) [DecidablePred P] [DecidablePred Q]
    (h : ∀ i, P i → Q i) : finCount P ≤ finCount Q := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [finCount]
    have h1 := ih (fun i => P i.castSucc) (fun i => Q i.castSucc) (fun i hi => h i.castSucc hi)
    have h2 : (if P ⟨n, Nat.lt_succ_self n⟩ then 1 else 0) ≤
              (if Q ⟨n, Nat.lt_succ_self n⟩ then 1 else 0) := by
      split
      · rename_i hp
        simp [h ⟨n, Nat.lt_succ_self n⟩ hp]
      · omega
    omega

/-- Maximum of `f : Fin n → Int` over a non-empty index set (`0 < n`). -/
def finMax : {n : Nat} → (0 < n) → (Fin n → Int) → Int
  | 0, h, _ => absurd h (Nat.lt_irrefl 0)
  | 1, _, f => f ⟨0, Nat.zero_lt_one⟩
  | n + 2, _, f =>
    max (finMax (Nat.zero_lt_succ n) (fun i => f i.castSucc))
        (f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩)

theorem le_finMax {n : Nat} (hn : 0 < n) (f : Fin n → Int) (i : Fin n) :
    f i ≤ finMax hn f := by
  induction n with
  | zero => exact absurd hn (Nat.lt_irrefl 0)
  | succ m ih =>
    cases m with
    | zero =>
      have hi : i = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (by omega)
      rw [hi]; exact Int.le_refl _
    | succ k =>
      simp only [finMax]
      by_cases hlast : i.val = k + 1
      · have hi : i = ⟨k + 1, Nat.lt_succ_self (k + 1)⟩ := Fin.ext hlast
        rw [hi]
        exact Int.le_max_right _ _
      · have hlt : i.val < k + 1 := by omega
        have hcast : (⟨i.val, hlt⟩ : Fin (k + 1)).castSucc = i := Fin.ext rfl
        have hprev := ih (Nat.zero_lt_succ k) (fun j => f j.castSucc) ⟨i.val, hlt⟩
        rw [hcast] at hprev
        exact Int.le_trans hprev (Int.le_max_left _ _)

theorem finMax_le {n : Nat} (hn : 0 < n) (f : Fin n → Int) (b : Int)
    (h : ∀ i : Fin n, f i ≤ b) : finMax hn f ≤ b := by
  induction n with
  | zero => exact absurd hn (Nat.lt_irrefl 0)
  | succ m ih =>
    cases m with
    | zero => exact h ⟨0, Nat.zero_lt_one⟩
    | succ k =>
      simp only [finMax]
      exact Int.max_le.mpr
        ⟨ih (Nat.zero_lt_succ k) (fun j => f j.castSucc) (fun j => h j.castSucc),
         h ⟨k + 1, Nat.lt_succ_self (k + 1)⟩⟩

theorem finMax_mono {n : Nat} (hn : 0 < n) {f g : Fin n → Int}
    (h : ∀ i : Fin n, f i ≤ g i) : finMax hn f ≤ finMax hn g :=
  finMax_le hn f (finMax hn g) (fun i => Int.le_trans (h i) (le_finMax hn g i))

theorem finMax_sub_const {n : Nat} (hn : 0 < n) (f : Fin n → Int) (c : Int) :
    finMax hn (fun i => f i - c) = finMax hn f - c := by
  apply Int.le_antisymm
  · apply finMax_le
    intro i
    have hi := le_finMax hn f i
    omega
  · have hle : finMax hn f ≤ finMax hn (fun i => f i - c) + c := by
      apply finMax_le
      intro i
      have hi := le_finMax hn (fun k => f k - c) i
      omega
    omega

/-- Global maximizer predicate on `Fin V`. -/
def IsGlobalMax {V : Nat} (s : Fin V → Int) (i : Fin V) : Prop :=
  ∀ k : Fin V, s k ≤ s i

/-- Lowest-index deterministic tie-breaking maximizer predicate on `Fin V`. -/
def IsLowestMax {V : Nat} (s : Fin V → Int) (i : Fin V) : Prop :=
  (∀ k : Fin V, s k ≤ s i) ∧ (∀ k : Fin V, s k = s i → i.val ≤ k.val)

/-- Restricted lowest-index deterministic tie-breaking maximizer predicate on `{i | P i}`. -/
def IsLowestMaxOn {V : Nat} (P : Fin V → Prop) (s : Fin V → Int) (i : Fin V) : Prop :=
  P i ∧ (∀ k : Fin V, P k → s k ≤ s i) ∧ (∀ k : Fin V, P k → s k = s i → i.val ≤ k.val)

theorem isLowestMax_unique {V : Nat} {s : Fin V → Int} {i j : Fin V}
    (hi : IsLowestMax s i) (hj : IsLowestMax s j) : i = j := by
  have heq : s i = s j := Int.le_antisymm (hj.1 i) (hi.1 j)
  have h1 : i.val ≤ j.val := hi.2 j heq.symm
  have h2 : j.val ≤ i.val := hj.2 i heq
  exact Fin.ext (Nat.le_antisymm h1 h2)

theorem isLowestMaxOn_unique {V : Nat} {P : Fin V → Prop} {s : Fin V → Int} {i j : Fin V}
    (hi : IsLowestMaxOn P s i) (hj : IsLowestMaxOn P s j) : i = j := by
  have heq : s i = s j := Int.le_antisymm (hj.2.1 i hi.1) (hi.2.1 j hj.1)
  have h1 : i.val ≤ j.val := hi.2.2 j hj.1 heq.symm
  have h2 : j.val ≤ i.val := hj.2.2 i hi.1 heq
  exact Fin.ext (Nat.le_antisymm h1 h2)

/-- Computable lowest-index argmax over `Fin n` (`0 < n`). -/
def argmaxLowest : {n : Nat} → (0 < n) → (Fin n → Int) → Fin n
  | 0, h, _ => absurd h (Nat.lt_irrefl 0)
  | 1, _, _ => ⟨0, Nat.zero_lt_one⟩
  | n + 2, _, f =>
    let prev := argmaxLowest (Nat.zero_lt_succ n) (fun i => f i.castSucc)
    let last : Fin (n + 2) := ⟨n + 1, Nat.lt_succ_self (n + 1)⟩
    if f prev.castSucc < f last then last else prev.castSucc

theorem argmaxLowest_spec {n : Nat} (hn : 0 < n) (f : Fin n → Int) :
    IsLowestMax f (argmaxLowest hn f) := by
  induction n with
  | zero => exact absurd hn (Nat.lt_irrefl 0)
  | succ m ih =>
    cases m with
    | zero =>
      refine ⟨?_, ?_⟩
      · intro k
        have hk : k = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (by omega)
        rw [hk]; exact Int.le_refl _
      · intro k _
        simp [argmaxLowest]
    | succ k =>
      simp only [argmaxLowest]
      have hprev := ih (Nat.zero_lt_succ k) (fun i => f i.castSucc)
      let prev := argmaxLowest (Nat.zero_lt_succ k) (fun i => f i.castSucc)
      let last : Fin (k + 2) := ⟨k + 1, Nat.lt_succ_self (k + 1)⟩
      change IsLowestMax f (if f prev.castSucc < f last then last else prev.castSucc)
      split
      · rename_i hlt
        refine ⟨?_, ?_⟩
        · intro x
          by_cases hx : x.val = k + 1
          · have : x = last := Fin.ext hx
            rw [this]; exact Int.le_refl _
          · have hxlt : x.val < k + 1 := by omega
            have hcast : (⟨x.val, hxlt⟩ : Fin (k + 1)).castSucc = x := Fin.ext rfl
            have hxle : f (⟨x.val, hxlt⟩ : Fin (k + 1)).castSucc ≤ f prev.castSucc :=
              hprev.1 ⟨x.val, hxlt⟩
            rw [hcast] at hxle
            omega
        · intro x hx
          by_cases hxlast : x.val = k + 1
          · omega
          · have hxlt : x.val < k + 1 := by omega
            have hcast : (⟨x.val, hxlt⟩ : Fin (k + 1)).castSucc = x := Fin.ext rfl
            have hxle : f (⟨x.val, hxlt⟩ : Fin (k + 1)).castSucc ≤ f prev.castSucc :=
              hprev.1 ⟨x.val, hxlt⟩
            rw [hcast] at hxle
            omega
      · rename_i hnotlt
        refine ⟨?_, ?_⟩
        · intro x
          by_cases hx : x.val = k + 1
          · have : x = last := Fin.ext hx
            rw [this]; omega
          · have hxlt : x.val < k + 1 := by omega
            have hcast : (⟨x.val, hxlt⟩ : Fin (k + 1)).castSucc = x := Fin.ext rfl
            have hxle : f (⟨x.val, hxlt⟩ : Fin (k + 1)).castSucc ≤ f prev.castSucc :=
              hprev.1 ⟨x.val, hxlt⟩
            rw [hcast] at hxle
            exact hxle
        · intro x hx
          by_cases hxlast : x.val = k + 1
          · have : prev.castSucc.val < k + 1 := prev.isLt
            omega
          · have hxlt : x.val < k + 1 := by omega
            have hcast : (⟨x.val, hxlt⟩ : Fin (k + 1)).castSucc = x := Fin.ext rfl
            exact hprev.2 ⟨x.val, hxlt⟩ (by dsimp only; rw [hcast]; exact hx)

/-- Computable optional lowest-index argmax restricted to a decidable mask `M`. -/
def argmaxLowestOnOpt : {n : Nat} → (M : Fin n → Prop) → [DecidablePred M] →
    (Fin n → Int) → Option (Fin n)
  | 0, _, _, _ => none
  | n + 1, M, _, f =>
    let prev := argmaxLowestOnOpt (fun i : Fin n => M i.castSucc) (fun i => f i.castSucc)
    let last : Fin (n + 1) := ⟨n, Nat.lt_succ_self n⟩
    match prev with
    | none => if M last then some last else none
    | some p => if M last ∧ f p.castSucc < f last then some last else some p.castSucc

theorem argmaxLowestOnOpt_eq_none_iff {n : Nat} (M : Fin n → Prop) [DecidablePred M]
    (f : Fin n → Int) : argmaxLowestOnOpt M f = none ↔ ∀ i : Fin n, ¬ M i := by
  induction n with
  | zero =>
    constructor
    · intro _ i; exact Fin.elim0 i
    · intro _; rfl
  | succ n ih =>
    cases hprev : argmaxLowestOnOpt (fun i : Fin n => M i.castSucc) (fun i => f i.castSucc) with
    | none =>
      have hnone := (ih (fun i => M i.castSucc) (fun i => f i.castSucc)).mp hprev
      simp only [argmaxLowestOnOpt, hprev]
      constructor
      · intro h
        by_cases hlast : M ⟨n, Nat.lt_succ_self n⟩
        · simp [hlast] at h
        · intro i
          by_cases hi : i.val = n
          · have : i = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hi
            rw [this]; exact hlast
          · have hlt : i.val < n := by omega
            have hcast : (⟨i.val, hlt⟩ : Fin n).castSucc = i := Fin.ext rfl
            rw [← hcast]; exact hnone ⟨i.val, hlt⟩
      · intro hall
        have hnotlast : ¬ M ⟨n, Nat.lt_succ_self n⟩ := hall ⟨n, Nat.lt_succ_self n⟩
        simp [hnotlast]
    | some p =>
      have hnotnone : argmaxLowestOnOpt (fun i : Fin n => M i.castSucc) (fun i => f i.castSucc) ≠ none := by
        rw [hprev]; simp
      simp only [argmaxLowestOnOpt, hprev]
      constructor
      · intro h
        by_cases hcond : M ⟨n, Nat.lt_succ_self n⟩ ∧ f p.castSucc < f ⟨n, Nat.lt_succ_self n⟩
        · simp [hcond] at h
        · simp [hcond] at h
      · intro hall
        have hnone := (ih (fun i => M i.castSucc) (fun i => f i.castSucc)).mpr (fun i => hall i.castSucc)
        exact absurd hnone hnotnone

theorem argmaxLowestOnOpt_isSome {n : Nat} (M : Fin n → Prop) [DecidablePred M]
    (f : Fin n → Int) (hM : ∃ k : Fin n, M k) :
    (argmaxLowestOnOpt M f).isSome = true := by
  cases h : argmaxLowestOnOpt M f with
  | none =>
    have hall := (argmaxLowestOnOpt_eq_none_iff M f).mp h
    rcases hM with ⟨k, hk⟩
    exact absurd hk (hall k)
  | some _ => rfl

theorem argmaxLowestOnOpt_spec {n : Nat} (M : Fin n → Prop) [DecidablePred M]
    (f : Fin n → Int) {i : Fin n} (h : argmaxLowestOnOpt M f = some i) :
    IsLowestMaxOn M f i := by
  induction n with
  | zero => simp [argmaxLowestOnOpt] at h
  | succ n ih =>
    cases hprev : argmaxLowestOnOpt (fun k : Fin n => M k.castSucc) (fun k => f k.castSucc) with
    | none =>
      have hnone := (argmaxLowestOnOpt_eq_none_iff (fun k : Fin n => M k.castSucc)
        (fun k => f k.castSucc)).mp hprev
      simp only [argmaxLowestOnOpt, hprev] at h
      by_cases hlast : M ⟨n, Nat.lt_succ_self n⟩
      · simp only [hlast, ↓reduceIte] at h
        have hi : ⟨n, Nat.lt_succ_self n⟩ = i := Option.some.inj h
        subst hi
        refine ⟨hlast, ?_, ?_⟩
        · intro k hk
          by_cases hkn : k.val = n
          · have : k = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hkn
            rw [this]; exact Int.le_refl _
          · have hlt : k.val < n := by omega
            have hcast : (⟨k.val, hlt⟩ : Fin n).castSucc = k := Fin.ext rfl
            rw [← hcast] at hk
            exact absurd hk (hnone ⟨k.val, hlt⟩)
        · intro k hk _
          by_cases hkn : k.val = n
          · omega
          · have hlt : k.val < n := by omega
            have hcast : (⟨k.val, hlt⟩ : Fin n).castSucc = k := Fin.ext rfl
            rw [← hcast] at hk
            exact absurd hk (hnone ⟨k.val, hlt⟩)
      · simp [hlast] at h
    | some p =>
      have hp := ih (fun k : Fin n => M k.castSucc) (fun k => f k.castSucc) hprev
      simp only [argmaxLowestOnOpt, hprev] at h
      by_cases hcond : M ⟨n, Nat.lt_succ_self n⟩ ∧ f p.castSucc < f ⟨n, Nat.lt_succ_self n⟩
      · simp only [hcond] at h
        have hi : ⟨n, Nat.lt_succ_self n⟩ = i := Option.some.inj h
        subst hi
        rcases hcond with ⟨hlast, hlt⟩
        refine ⟨hlast, ?_, ?_⟩
        · intro k hk
          by_cases hkn : k.val = n
          · have : k = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hkn
            rw [this]; exact Int.le_refl _
          · have hklt : k.val < n := by omega
            have hcast : (⟨k.val, hklt⟩ : Fin n).castSucc = k := Fin.ext rfl
            have hkle : f (⟨k.val, hklt⟩ : Fin n).castSucc ≤ f p.castSucc :=
              hp.2.1 ⟨k.val, hklt⟩ (by dsimp only; rw [hcast]; exact hk)
            rw [hcast] at hkle
            omega
        · intro k hk hkeq
          by_cases hkn : k.val = n
          · omega
          · have hklt : k.val < n := by omega
            have hcast : (⟨k.val, hklt⟩ : Fin n).castSucc = k := Fin.ext rfl
            have hkle : f (⟨k.val, hklt⟩ : Fin n).castSucc ≤ f p.castSucc :=
              hp.2.1 ⟨k.val, hklt⟩ (by dsimp only; rw [hcast]; exact hk)
            rw [hcast] at hkle
            omega
      · simp only [hcond, ite_false] at h
        have hi : p.castSucc = i := Option.some.inj h
        subst hi
        refine ⟨hp.1, ?_, ?_⟩
        · intro k hk
          by_cases hkn : k.val = n
          · have hkeq : k = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hkn
            rw [hkeq] at hk ⊢
            by_cases hle : f ⟨n, Nat.lt_succ_self n⟩ ≤ f p.castSucc
            · exact hle
            · exact absurd ⟨hk, by omega⟩ hcond
          · have hklt : k.val < n := by omega
            have hcast : (⟨k.val, hklt⟩ : Fin n).castSucc = k := Fin.ext rfl
            have hkle : f (⟨k.val, hklt⟩ : Fin n).castSucc ≤ f p.castSucc :=
              hp.2.1 ⟨k.val, hklt⟩ (by dsimp only; rw [hcast]; exact hk)
            rw [hcast] at hkle
            exact hkle
        · intro k hk hkeq
          by_cases hkn : k.val = n
          · have : p.castSucc.val < n := p.isLt
            omega
          · have hklt : k.val < n := by omega
            have hcast : (⟨k.val, hklt⟩ : Fin n).castSucc = k := Fin.ext rfl
            exact hp.2.2 ⟨k.val, hklt⟩ (by dsimp only; rw [hcast]; exact hk)
              (by dsimp only; rw [hcast]; exact hkeq)

/-- Computable constructive lowest-index argmax over a non-empty decidable mask `M`. -/
def argmaxLowestOn {n : Nat} (M : Fin n → Prop) [DecidablePred M]
    (f : Fin n → Int) (hM : ∃ k : Fin n, M k) : Fin n :=
  (argmaxLowestOnOpt M f).get (argmaxLowestOnOpt_isSome M f hM)

theorem argmaxLowestOn_spec {n : Nat} (M : Fin n → Prop) [DecidablePred M]
    (f : Fin n → Int) (hM : ∃ k : Fin n, M k) :
    IsLowestMaxOn M f (argmaxLowestOn M f hM) := by
  unfold argmaxLowestOn
  exact argmaxLowestOnOpt_spec M f (Option.some_get (argmaxLowestOnOpt_isSome M f hM)).symm

/-- Maximum of `f` restricted to a non-empty decidable mask `M`. -/
def finMaxOn {n : Nat} (M : Fin n → Prop) [DecidablePred M]
    (f : Fin n → Int) (hM : ∃ k : Fin n, M k) : Int :=
  f (argmaxLowestOn M f hM)

theorem le_finMaxOn {n : Nat} (M : Fin n → Prop) [DecidablePred M]
    (f : Fin n → Int) (hM : ∃ k : Fin n, M k) {i : Fin n} (hi : M i) :
    f i ≤ finMaxOn M f hM :=
  (argmaxLowestOn_spec M f hM).2.1 i hi

theorem finMaxOn_le {n : Nat} (M : Fin n → Prop) [DecidablePred M]
    (f : Fin n → Int) (hM : ∃ k : Fin n, M k) (b : Int)
    (h : ∀ i : Fin n, M i → f i ≤ b) : finMaxOn M f hM ≤ b :=
  h (argmaxLowestOn M f hM) (argmaxLowestOn_spec M f hM).1

theorem finMaxOn_mono {n : Nat} (M : Fin n → Prop) [DecidablePred M]
    {f g : Fin n → Int} (hM : ∃ k : Fin n, M k) (h : ∀ i, M i → f i ≤ g i) :
    finMaxOn M f hM ≤ finMaxOn M g hM :=
  finMaxOn_le M f hM (finMaxOn M g hM) (fun i hi => Int.le_trans (h i hi) (le_finMaxOn M g hM hi))

/-! ## Section 2: Theorem 1 — Safe Threshold & Deterministic Tie-Preservation -/

/-- Exact-leader screening threshold `T = max (max_i L i) (s j)`. -/
def exactLeaderThreshold {V : Nat} (hV : 0 < V)
    (L s : Fin V → Int) (j : Fin V) : Int :=
  max (finMax hV L) (s j)

/-- Theorem 1.1: `T = max (max_i L i) (s j) ≤ max_i s i`. -/
theorem theorem1_threshold_safe {V : Nat} (hV : 0 < V)
    (L U s : Fin V → Int) (j : Fin V)
    (hBounds : ∀ i : Fin V, L i ≤ s i ∧ s i ≤ U i) :
    exactLeaderThreshold hV L s j ≤ finMax hV s := by
  unfold exactLeaderThreshold
  apply Int.max_le.mpr
  constructor
  · exact finMax_mono hV (fun i => (hBounds i).1)
  · exact le_finMax hV s j

/-- Theorem 1.2: Every global maximizer `i*` satisfies `U i* ≥ T` (never discarded). -/
theorem theorem1_global_maximizer_survives {V : Nat} (hV : 0 < V)
    (L U s : Fin V → Int) (j iStar : Fin V)
    (hBounds : ∀ i : Fin V, L i ≤ s i ∧ s i ≤ U i)
    (hMax : IsGlobalMax s iStar) :
    exactLeaderThreshold hV L s j ≤ U iStar := by
  have hT : exactLeaderThreshold hV L s j ≤ finMax hV s :=
    theorem1_threshold_safe hV L U s j hBounds
  have hS : finMax hV s ≤ s iStar := finMax_le hV s (s iStar) hMax
  exact Int.le_trans (Int.le_trans hT hS) (hBounds iStar).2

/-- Theorem 1.3a: The lowest-index deterministic tie winner survives screening (`U i* ≥ T`). -/
theorem theorem1_lowest_tie_winner_survives {V : Nat} (hV : 0 < V)
    (L U s : Fin V → Int) (j iStar : Fin V)
    (hBounds : ∀ i : Fin V, L i ≤ s i ∧ s i ≤ U i)
    (hLow : IsLowestMax s iStar) :
    exactLeaderThreshold hV L s j ≤ U iStar :=
  theorem1_global_maximizer_survives hV L U s j iStar hBounds hLow.1

/-- Theorem 1.3b: The lowest-index deterministic tie winner over `Fin V` is identical to
    the lowest-index maximizer over the retained set `{i | U i ≥ T}`. -/
theorem theorem1_lowest_tie_winner_preserved {V : Nat} (hV : 0 < V)
    (L U s : Fin V → Int) (j iStar : Fin V)
    (hBounds : ∀ i : Fin V, L i ≤ s i ∧ s i ≤ U i) :
    IsLowestMaxOn (fun i => exactLeaderThreshold hV L s j ≤ U i) s iStar ↔
      IsLowestMax s iStar := by
  let T := exactLeaderThreshold hV L s j
  change IsLowestMaxOn (fun i => T ≤ U i) s iStar ↔ IsLowestMax s iStar
  constructor
  · intro hOn
    let gStar := argmaxLowest hV s
    have hgLow : IsLowestMax s gStar := argmaxLowest_spec hV s
    have hgSurv : T ≤ U gStar :=
      theorem1_lowest_tie_winner_survives hV L U s j gStar hBounds hgLow
    have hgOn : IsLowestMaxOn (fun i => T ≤ U i) s gStar :=
      ⟨hgSurv, fun k _ => hgLow.1 k, fun k _ hk => hgLow.2 k hk⟩
    have heq : iStar = gStar := isLowestMaxOn_unique hOn hgOn
    rw [heq]; exact hgLow
  · intro hLow
    refine ⟨theorem1_lowest_tie_winner_survives hV L U s j iStar hBounds hLow, ?_, ?_⟩
    · intro k _; exact hLow.1 k
    · intro k _ hk; exact hLow.2 k hk

/-- Theorem 1.4a: `T ≥ T_0 = max_i L i`. -/
theorem theorem1_threshold_ge_T0 {V : Nat} (hV : 0 < V)
    (L s : Fin V → Int) (j : Fin V) :
    finMax hV L ≤ exactLeaderThreshold hV L s j :=
  Int.le_max_left _ _

/-- Theorem 1.4b: Survivor set `{i | U i ≥ T}` is a subset of `{i | U i ≥ T_0}`
    (provably never looser than `max(lb)`). -/
theorem theorem1_survivor_subset_T0 {V : Nat} (hV : 0 < V)
    (L U s : Fin V → Int) (j i : Fin V)
    (hSurv : exactLeaderThreshold hV L s j ≤ U i) :
    finMax hV L ≤ U i :=
  Int.le_trans (theorem1_threshold_ge_T0 hV L s j) hSurv

/-- Theorem 1.4c: Survivor count under `T` is provably `≤` survivor count under `T_0`. -/
theorem theorem1_survivor_count_le_T0 {V : Nat} (hV : 0 < V)
    (L U s : Fin V → Int) (j : Fin V) :
    finCount (fun i => exactLeaderThreshold hV L s j ≤ U i) ≤
      finCount (fun i => finMax hV L ≤ U i) :=
  finCount_mono _ _ (fun i hi => theorem1_survivor_subset_T0 hV L U s j i hi)

/-- Executable Proof-Carrying Certified Argmax Kernel:
    computes `T = max (max_i L i) (s j)`, retains `{i | U i ≥ T}`, and returns the
    lowest-index maximizer of `s` over the survivor set. -/
def certifiedArgmax {V : Nat} (hV : 0 < V)
    (L U s : Fin V → Int) (j : Fin V)
    (hBounds : ∀ i : Fin V, L i ≤ s i ∧ s i ≤ U i) : Fin V :=
  let T := exactLeaderThreshold hV L s j
  let hNonEmpty : ∃ k : Fin V, T ≤ U k :=
    ⟨argmaxLowest hV s,
      theorem1_lowest_tie_winner_survives hV L U s j (argmaxLowest hV s) hBounds
        (argmaxLowest_spec hV s)⟩
  argmaxLowestOn (fun i => T ≤ U i) s hNonEmpty

/-- Theorem 1.5 (Executable Kernel Exactness): `certifiedArgmax` returns the exact same
    `Fin V` index as brute-force `argmaxLowest s`, including deterministic tie-breaking. -/
theorem theorem1_certifiedArgmax_exact {V : Nat} (hV : 0 < V)
    (L U s : Fin V → Int) (j : Fin V)
    (hBounds : ∀ i : Fin V, L i ≤ s i ∧ s i ≤ U i) :
    certifiedArgmax hV L U s j hBounds = argmaxLowest hV s := by
  have hNonEmpty : ∃ k : Fin V, exactLeaderThreshold hV L s j ≤ U k :=
    ⟨argmaxLowest hV s,
      theorem1_lowest_tie_winner_survives hV L U s j (argmaxLowest hV s) hBounds
        (argmaxLowest_spec hV s)⟩
  have hOn : IsLowestMaxOn (fun i => exactLeaderThreshold hV L s j ≤ U i) s
      (certifiedArgmax hV L U s j hBounds) :=
    argmaxLowestOn_spec (fun i => exactLeaderThreshold hV L s j ≤ U i) s hNonEmpty
  have hLow : IsLowestMax s (certifiedArgmax hV L U s j hBounds) :=
    (theorem1_lowest_tie_winner_preserved hV L U s j _ hBounds).mp hOn
  exact isLowestMax_unique hLow (argmaxLowest_spec hV s)

/-! ## Section 3: Theorem 2 — Equal-Radius Exact-Leader Margin Formula -/

/-- Theorem 2.1: Sound equal-radius enclosure `m j - R ≤ s j ≤ m j + R` forces the
    leader's signed error `e_j = m j - s j` into `[-R, R]`. -/
theorem theorem2_signed_error_bounds {V : Nat} (m s : Fin V → Int) (R : Int) (j : Fin V)
    (hSound : m j - R ≤ s j ∧ s j ≤ m j + R) :
    -R ≤ m j - s j ∧ m j - s j ≤ R := by
  omega

/-- Theorem 2.2: Under equal-radius lower bounds `L i = m i - R`, if `j = argmax m`,
    then `T_0 = max_i L i = m j - R`. -/
theorem theorem2_T0_eq_leader_lb {V : Nat} (hV : 0 < V) (m : Fin V → Int) (R : Int)
    (j : Fin V) (hLeader : IsGlobalMax m j) :
    finMax hV (fun i => m i - R) = m j - R := by
  rw [finMax_sub_const hV m R]
  have hm : finMax hV m = m j :=
    Int.le_antisymm (finMax_le hV m (m j) hLeader) (le_finMax hV m j)
  rw [hm]

/-- Theorem 2.3: Under equal-radius bounds and `j = argmax m`, the exact-leader threshold
    `T = max (max_i L i) (s j)` simplifies identically to `s j`. -/
theorem theorem2_threshold_eq_leader_score {V : Nat} (hV : 0 < V)
    (m s : Fin V → Int) (R : Int) (j : Fin V)
    (hLeader : IsGlobalMax m j)
    (hSoundJ : m j - R ≤ s j) :
    exactLeaderThreshold hV (fun i => m i - R) s j = s j := by
  unfold exactLeaderThreshold
  rw [theorem2_T0_eq_leader_lb hV m R j hLeader]
  exact Int.max_eq_right hSoundJ

/-- Theorem 2.4 (Exact-Leader Margin Formula): Row `i` is discarded (`U i < s j`)
    iff `m j - m i > R + e_j`, where `e_j = m j - s j`. -/
theorem theorem2_discard_iff_exact_leader {V : Nat} (m s : Fin V → Int) (R : Int)
    (i j : Fin V) :
    m i + R < s j ↔ m j - m i > R + (m j - s j) := by
  omega

/-- Theorem 2.5 (`max L` Margin Formula): Under `T_0 = max_k (m k - R)` with `j = argmax m`,
    row `i` is discarded (`U i < T_0`) iff `m j - m i > 2 * R`. -/
theorem theorem2_discard_iff_maxL {V : Nat} (hV : 0 < V) (m : Fin V → Int) (R : Int)
    (i j : Fin V) (hLeader : IsGlobalMax m j) :
    m i + R < finMax hV (fun k => m k - R) ↔ m j - m i > 2 * R := by
  rw [theorem2_T0_eq_leader_lb hV m R j hLeader]
  omega

/-- Theorem 2.6: The exact-leader discard margin `R + e_j` lies in `[0, 2 * R]`. -/
theorem theorem2_margin_range {V : Nat} (m s : Fin V → Int) (R : Int) (j : Fin V)
    (hSoundJ : m j - R ≤ s j ∧ s j ≤ m j + R) :
    0 ≤ R + (m j - s j) ∧ R + (m j - s j) ≤ 2 * R := by
  omega

/-- Theorem 2.7 (Tightness of `[0, 2 * R]`): Both endpoints (`0` and `2 * R`) and the
    zero-error midpoint (`R`, strictly half of `2 * R`) are achieved within `[-R, R]`. -/
theorem theorem2_margin_range_tight (R : Int) (hR : 0 ≤ R) :
    (∃ e : Int, (-R ≤ e ∧ e ≤ R) ∧ R + e = 0) ∧
    (∃ e : Int, (-R ≤ e ∧ e ≤ R) ∧ R + e = R) ∧
    (∃ e : Int, (-R ≤ e ∧ e ≤ R) ∧ R + e = 2 * R) := by
  exact ⟨⟨-R, ⟨by omega, by omega⟩, by omega⟩,
         ⟨0, ⟨by omega, by omega⟩, by omega⟩,
         ⟨R, ⟨by omega, by omega⟩, by omega⟩⟩

/-- Theorem 2.8: Any row discarded by `max L` is necessarily discarded by exact-leader `s j`. -/
theorem theorem2_exact_leader_dominates_maxL {V : Nat} (hV : 0 < V)
    (m s : Fin V → Int) (R : Int) (i j : Fin V)
    (hLeader : IsGlobalMax m j) (hSoundJ : m j - R ≤ s j)
    (hDisc : m i + R < finMax hV (fun k => m k - R)) :
    m i + R < s j := by
  rw [theorem2_T0_eq_leader_lb hV m R j hLeader] at hDisc
  omega

/-! ## Section 4: Theorem 3 — Bit-Plane Split, `Peel-k` Decomposition & DP4A Soundness -/

/-! ### Theorem 3A: Lossless 4-Bit + 4-Bit Bit-Plane Split & Centered Residual Bound -/

/-- High 4-bit nibble `h = (q + 128) / 16` for signed INT8 `q ∈ [-128, 127]`. -/
def highNibble (q : Int) : Int := (q + 128) / 16

/-- Low 4-bit nibble `l = (q + 128) % 16` for signed INT8 `q ∈ [-128, 127]`. -/
def lowNibble (q : Int) : Int := (q + 128) % 16

/-- Integer `2×`-scaled midpoint weight depending solely on the high nibble `h`:
    `midScaled2 q = 2 * (16 * h - 128) + 15 = 32 * h - 241`. -/
def midScaled2 (q : Int) : Int := 32 * highNibble q - 241

/-- Integer `2×`-scaled centered low-nibble residual `2 * l - 15` (avoids fractions). -/
def resScaled2 (q : Int) : Int := 2 * lowNibble q - 15

/-- Theorem 3A.1: For `q ∈ [-128, 127]`, both nibbles lie in `[0, 15]`. -/
theorem theorem3a_bitplane_range (q : Int) (hlo : -128 ≤ q) (hhi : q ≤ 127) :
    (0 ≤ highNibble q ∧ highNibble q ≤ 15) ∧
    (0 ≤ lowNibble q ∧ lowNibble q ≤ 15) := by
  unfold highNibble lowNibble
  omega

/-- Theorem 3A.2: Lossless bit-for-bit reconstruction `q + 128 = 16 * h + l`. -/
theorem theorem3a_bitplane_lossless (q : Int) :
    q + 128 = 16 * highNibble q + lowNibble q := by
  unfold highNibble lowNibble
  omega

/-- Theorem 3A.3: Signed reconstruction `q = 16 * h + l - 128`. -/
theorem theorem3a_bitplane_reconstruct_q (q : Int) :
    q = 16 * highNibble q + lowNibble q - 128 := by
  have h := theorem3a_bitplane_lossless q
  omega

/-- Theorem 3A.4: Uniqueness of the `(h, l) ∈ [0, 15]²` bit-plane representation. -/
theorem theorem3a_bitplane_unique (q h l : Int)
    (hl : 0 ≤ l ∧ l ≤ 15)
    (hrec : q + 128 = 16 * h + l) :
    h = highNibble q ∧ l = lowNibble q := by
  unfold highNibble lowNibble
  omega

/-- Theorem 3A.5: Exact `2×`-scaled midpoint + centered-residual decomposition. -/
theorem theorem3a_centered_reconstruction (q : Int) :
    2 * q = midScaled2 q + resScaled2 q := by
  unfold midScaled2 resScaled2
  have h := theorem3a_bitplane_lossless q
  omega

/-- Theorem 3A.6: Exact centered residual bound `|2 * l - 15| ≤ 15` (and `-15 ≤ 2*l - 15 ≤ 15`). -/
theorem theorem3a_centered_residual_bound (q : Int) (hlo : -128 ≤ q) (hhi : q ≤ 127) :
    iabs (resScaled2 q) ≤ 15 := by
  have hrange := (theorem3a_bitplane_range q hlo hhi).2
  unfold resScaled2 iabs
  split <;> omega

/-- Theorem 3A.7: Exact vector-level `2×`-scaled dot-product decomposition. -/
theorem theorem3a_bitplane_dot_decomposition {d : Nat} (q x : Fin d → Int) :
    2 * dot q x = dot (fun c => midScaled2 (q c)) x + dot (fun c => resScaled2 (q c)) x := by
  unfold dot
  rw [← finSum_mul_left, ← finSum_add]
  apply finSum_congr
  intro c
  have h := theorem3a_centered_reconstruction (q c)
  rw [← Int.add_mul, ← h, Int.mul_assoc]

/-- Theorem 3A.8 (L1 Bit-Plane Radius Soundness):
    `|2 * dot(q, x) - dot(w_mid2, x)| ≤ 15 * ||x||_1`. -/
theorem theorem3a_bitplane_dot_l1_sound {d : Nat} (q x : Fin d → Int)
    (hq : ∀ c : Fin d, -128 ≤ q c ∧ q c ≤ 127) :
    iabs (2 * dot q x - dot (fun c => midScaled2 (q c)) x) ≤ 15 * l1Norm x := by
  have hdec := theorem3a_bitplane_dot_decomposition q x
  have hdiff : 2 * dot q x - dot (fun c => midScaled2 (q c)) x =
      dot (fun c => resScaled2 (q c)) x := by omega
  rw [hdiff]
  unfold dot l1Norm
  rw [← finSum_mul_left]
  refine Int.le_trans (iabs_finSum_le _) (finSum_le_finSum ?_)
  intro c
  rw [iabs_mul]
  have hres := theorem3a_centered_residual_bound (q c) (hq c).1 (hq c).2
  exact Int.mul_le_mul_of_nonneg_right hres (iabs_nonneg (x c))

/-- Theorem 3A.9 (Cauchy-Schwarz Bit-Plane Radius Soundness):
    `(2 * dot(q, x) - dot(w_mid2, x))^2 ≤ (225 * d) * ||x||_2^2`. -/
theorem theorem3a_bitplane_dot_cs_sound {d : Nat} (q x : Fin d → Int)
    (hq : ∀ c : Fin d, -128 ≤ q c ∧ q c ≤ 127) :
    (2 * dot q x - dot (fun c => midScaled2 (q c)) x) *
      (2 * dot q x - dot (fun c => midScaled2 (q c)) x) ≤
      (225 * (d : Int)) * l2NormSq x := by
  have hdec := theorem3a_bitplane_dot_decomposition q x
  have hdiff : 2 * dot q x - dot (fun c => midScaled2 (q c)) x =
      dot (fun c => resScaled2 (q c)) x := by omega
  rw [hdiff]
  have hcs := cauchy_schwarz_int (fun c => resScaled2 (q c)) x
  have hres_l2 : l2NormSq (fun c => resScaled2 (q c)) ≤ 225 * (d : Int) := by
    unfold l2NormSq
    have hpt : ∀ c : Fin d, resScaled2 (q c) * resScaled2 (q c) ≤ 225 := by
      intro c
      have hb := theorem3a_centered_residual_bound (q c) (hq c).1 (hq c).2
      rw [← iabs_sq (resScaled2 (q c))]
      have ha : 0 ≤ iabs (resScaled2 (q c)) := iabs_nonneg _
      have h1 : iabs (resScaled2 (q c)) * iabs (resScaled2 (q c)) ≤ 15 * iabs (resScaled2 (q c)) :=
        Int.mul_le_mul_of_nonneg_right hb ha
      have h2 : 15 * iabs (resScaled2 (q c)) ≤ 15 * 15 :=
        Int.mul_le_mul_of_nonneg_left hb (by omega)
      omega
    have hsum := finSum_le_finSum hpt
    rw [finSum_const] at hsum
    rw [Int.mul_comm 225 (d : Int)]
    exact hsum
  exact Int.le_trans hcs (Int.mul_le_mul_of_nonneg_right hres_l2 (l2NormSq_nonneg x))

/-! ### Theorem 3B: Exact `Peel-k` Coordinate Decomposition & Residual Tightening -/

/-- Partial dot product restricted to coordinate mask `P : Fin d → Bool`. -/
def dotOn {d : Nat} (P : Fin d → Bool) (w x : Fin d → Int) : Int :=
  finSum (fun c => if P c then w c * x c else 0)

/-- Partial L1 norm restricted to coordinate mask `P : Fin d → Bool`. -/
def l1NormOn {d : Nat} (P : Fin d → Bool) (x : Fin d → Int) : Int :=
  finSum (fun c => if P c then iabs (x c) else 0)

/-- Partial squared L2 norm restricted to coordinate mask `P : Fin d → Bool`. -/
def l2NormSqOn {d : Nat} (P : Fin d → Bool) (x : Fin d → Int) : Int :=
  finSum (fun c => if P c then x c * x c else 0)

theorem l1NormOn_nonneg {d : Nat} (P : Fin d → Bool) (x : Fin d → Int) :
    0 ≤ l1NormOn P x := by
  unfold l1NormOn
  apply finSum_nonneg
  intro c
  cases hPc : P c <;> simp [iabs_nonneg]

/-- Theorem 3B.1 (Exact `Peel-k` Decomposition):
    `dot(w, x) = dot_P(w, x) + dot_R(w, x)` where `R = !P`. -/
theorem theorem3b_peel_exact_decomposition {d : Nat} (P : Fin d → Bool) (w x : Fin d → Int) :
    dot w x = dotOn P w x + dotOn (fun c => !P c) w x := by
  unfold dot dotOn
  rw [← finSum_add]
  apply finSum_congr
  intro c
  cases hPc : P c <;> simp [hPc]

/-- Theorem 3B.2 (Exact `Peel-k` Residual Isolation):
    When `w = w_mid + r_w`, evaluating peeled coordinates `P` exactly and residual
    coordinates `R = !P` with `w_mid` leaves error strictly on `R`:
    `dot(w, x) - (dot_P(w, x) + dot_R(w_mid, x)) = dot_R(r_w, x)`. -/
theorem theorem3b_peel_residual_exact {d : Nat} (P : Fin d → Bool)
    (w w_mid r_w x : Fin d → Int)
    (hw : ∀ c, w c = w_mid c + r_w c) :
    dot w x - (dotOn P w x + dotOn (fun c => !P c) w_mid x) =
      dotOn (fun c => !P c) r_w x := by
  rw [theorem3b_peel_exact_decomposition P w x]
  have hsub : dotOn P w x + dotOn (fun c => !P c) w x -
      (dotOn P w x + dotOn (fun c => !P c) w_mid x) =
      dotOn (fun c => !P c) w x - dotOn (fun c => !P c) w_mid x := by omega
  rw [hsub]
  unfold dotOn
  rw [← finSum_sub]
  apply finSum_congr
  intro c
  cases hPc : P c with
  | true => simp [hPc]
  | false =>
    simp only [hPc, Bool.not_false, ite_true]
    rw [hw c, Int.add_mul]
    omega

/-- Theorem 3B.3 (Peel-k Residual L1 Error Bound):
    If `|r_w c| ≤ B` for all `c`, then the Peel-k screening error is bounded strictly
    by `B * ||x_R||_1`. -/
theorem theorem3b_peel_l1_bound {d : Nat} (P : Fin d → Bool)
    (w w_mid r_w x : Fin d → Int) (B : Int)
    (hw : ∀ c, w c = w_mid c + r_w c)
    (hB : ∀ c, iabs (r_w c) ≤ B) :
    iabs (dot w x - (dotOn P w x + dotOn (fun c => !P c) w_mid x)) ≤
      B * l1NormOn (fun c => !P c) x := by
  rw [theorem3b_peel_residual_exact P w w_mid r_w x hw]
  unfold dotOn l1NormOn
  rw [← finSum_mul_left]
  refine Int.le_trans (iabs_finSum_le _) (finSum_le_finSum ?_)
  intro c
  cases hPc : P c with
  | true => simp [hPc, iabs]
  | false =>
    simp only [hPc, Bool.not_false, ite_true]
    rw [iabs_mul]
    exact Int.mul_le_mul_of_nonneg_right (hB c) (iabs_nonneg (x c))

/-- Theorem 3B.4 (Peel-k Residual Cauchy-Schwarz Bound):
    `(dot(w, x) - approx_P)^2 ≤ ||r_{w,R}||_2^2 * ||x_R||_2^2`. -/
theorem theorem3b_peel_cs_bound {d : Nat} (P : Fin d → Bool)
    (w w_mid r_w x : Fin d → Int)
    (hw : ∀ c, w c = w_mid c + r_w c) :
    (dot w x - (dotOn P w x + dotOn (fun c => !P c) w_mid x)) *
      (dot w x - (dotOn P w x + dotOn (fun c => !P c) w_mid x)) ≤
      l2NormSqOn (fun c => !P c) r_w * l2NormSqOn (fun c => !P c) x := by
  rw [theorem3b_peel_residual_exact P w w_mid r_w x hw]
  let rMask : Fin d → Int := fun c => if !P c then r_w c else 0
  let xMask : Fin d → Int := fun c => if !P c then x c else 0
  have hdot : dotOn (fun c => !P c) r_w x = dot rMask xMask := by
    unfold dotOn dot
    apply finSum_congr; intro c
    dsimp only [rMask, xMask]
    by_cases h : (!P c) = true <;> simp [h]
  have hr2 : l2NormSqOn (fun c => !P c) r_w = l2NormSq rMask := by
    unfold l2NormSqOn l2NormSq
    apply finSum_congr; intro c
    dsimp only [rMask]
    by_cases h : (!P c) = true <;> simp [h]
  have hx2 : l2NormSqOn (fun c => !P c) x = l2NormSq xMask := by
    unfold l2NormSqOn l2NormSq
    apply finSum_congr; intro c
    dsimp only [xMask]
    by_cases h : (!P c) = true <;> simp [h]
  rw [hdot, hr2, hx2]
  exact cauchy_schwarz_int rMask xMask

/-- Theorem 3B.5 (L1 Norm Partition & Strict Tightening):
    `||x||_1 = ||x_P||_1 + ||x_R||_1`, so `||x_R||_1 ≤ ||x||_1`, and peeling any
    nonzero coordinate `c ∈ P` strictly reduces the error radius whenever `B > 0`. -/
theorem theorem3b_peel_l1_partition {d : Nat} (P : Fin d → Bool) (x : Fin d → Int) :
    l1Norm x = l1NormOn P x + l1NormOn (fun c => !P c) x := by
  unfold l1Norm l1NormOn
  rw [← finSum_add]
  apply finSum_congr
  intro c
  cases hPc : P c <;> simp [hPc]

theorem theorem3b_peel_strict_tightening {d : Nat} (P : Fin d → Bool) (x : Fin d → Int)
    (B : Int) (hBpos : 0 < B) (hNz : ∃ c : Fin d, P c = true ∧ x c ≠ 0) :
    B * l1NormOn (fun c => !P c) x < B * l1Norm x := by
  have hlt : l1NormOn (fun c => !P c) x < l1Norm x := by
    unfold l1Norm l1NormOn
    apply finSum_lt_finSum
    · intro c
      cases hPc : P c
      · simp [hPc]
      · simp [hPc, iabs_nonneg]
    · rcases hNz with ⟨c, hPc, hxc⟩
      refine ⟨c, ?_⟩
      simp only [hPc, Bool.not_true, Bool.false_eq_true, ite_false]
      exact iabs_pos_of_ne_zero hxc
  exact Int.mul_lt_mul_of_pos_left hlt hBpos

/-- Theorem 3B.6 (Bit-Plane + Peel-k Specialization):
    Evaluating peeled coordinates at full INT8 precision and residual coordinates at
    4-bit high-nibble midpoint gives exact residual bound `15 * ||x_R||_1`. -/
theorem theorem3b_peel_bitplane_sound {d : Nat} (P : Fin d → Bool) (q x : Fin d → Int)
    (hq : ∀ c : Fin d, -128 ≤ q c ∧ q c ≤ 127) :
    iabs (2 * dot q x -
        (2 * dotOn P q x + dotOn (fun c => !P c) (fun c => midScaled2 (q c)) x)) ≤
      15 * l1NormOn (fun c => !P c) x := by
  have h2dot : 2 * dot q x = dot (fun c => 2 * q c) x := by
    unfold dot; rw [← finSum_mul_left]
    apply finSum_congr; intro c; rw [Int.mul_assoc]
  have h2dotP : 2 * dotOn P q x = dotOn P (fun c => 2 * q c) x := by
    unfold dotOn; rw [← finSum_mul_left]
    apply finSum_congr; intro c
    cases hPc : P c <;> simp [Int.mul_assoc]
  rw [h2dot, h2dotP]
  exact theorem3b_peel_l1_bound P (fun c => 2 * q c) (fun c => midScaled2 (q c))
    (fun c => resScaled2 (q c)) x 15
    (fun c => theorem3a_centered_reconstruction (q c))
    (fun c => theorem3a_centered_residual_bound (q c) (hq c).1 (hq c).2)

/-! ### Theorem 3C: DP4A Quantized-Activation + Quantized-Weight Joint Error Bound -/

/-- Theorem 3C.1 (Exact Joint Quantization Error Identity):
    For `w = w_mid + r_w` and `x = x_q + r_x`,
    `dot(w, x) - dot(w_mid, x_q) = dot(r_w, x_q) + dot(w, r_x)`. -/
theorem theorem3c_dp4a_exact_identity {d : Nat}
    (w w_mid r_w x x_q r_x : Fin d → Int)
    (hw : ∀ c, w c = w_mid c + r_w c)
    (hx : ∀ c, x c = x_q c + r_x c) :
    dot w x - dot w_mid x_q = dot r_w x_q + dot w r_x := by
  unfold dot
  rw [← finSum_sub, ← finSum_add]
  apply finSum_congr
  intro c
  rw [hx c, Int.mul_add]
  have h1 : w c * x_q c - w_mid c * x_q c = r_w c * x_q c := by
    rw [hw c, Int.add_mul]
    omega
  omega

/-- Theorem 3C.2 (Composite Triangle-Inequality Enclosure):
    `|dot(w, x) - dot(w_mid, x_q)| ≤ |dot(r_w, x_q)| + |dot(w, r_x)|`. -/
theorem theorem3c_dp4a_triangle_enclosure {d : Nat}
    (w w_mid r_w x x_q r_x : Fin d → Int)
    (hw : ∀ c, w c = w_mid c + r_w c)
    (hx : ∀ c, x c = x_q c + r_x c) :
    iabs (dot w x - dot w_mid x_q) ≤ iabs (dot r_w x_q) + iabs (dot w r_x) := by
  rw [theorem3c_dp4a_exact_identity w w_mid r_w x x_q r_x hw hx]
  exact iabs_add_le (dot r_w x_q) (dot w r_x)

/-- Theorem 3C.3 (Composite L1 Enclosure):
    If `|r_w c| ≤ B_w` and `|r_x c| ≤ B_x` coordinatewise, then
    `|dot(w, x) - dot(w_mid, x_q)| ≤ B_w * ||x_q||_1 + B_x * ||w||_1`. -/
theorem theorem3c_dp4a_l1_enclosure {d : Nat}
    (w w_mid r_w x x_q r_x : Fin d → Int) (B_w B_x : Int)
    (hw : ∀ c, w c = w_mid c + r_w c)
    (hx : ∀ c, x c = x_q c + r_x c)
    (hBw : ∀ c, iabs (r_w c) ≤ B_w)
    (hBx : ∀ c, iabs (r_x c) ≤ B_x) :
    iabs (dot w x - dot w_mid x_q) ≤ B_w * l1Norm x_q + B_x * l1Norm w := by
  have htri := theorem3c_dp4a_triangle_enclosure w w_mid r_w x x_q r_x hw hx
  have h1 : iabs (dot r_w x_q) ≤ B_w * l1Norm x_q := by
    unfold dot l1Norm
    rw [← finSum_mul_left]
    refine Int.le_trans (iabs_finSum_le _) (finSum_le_finSum ?_)
    intro c
    rw [iabs_mul]
    exact Int.mul_le_mul_of_nonneg_right (hBw c) (iabs_nonneg (x_q c))
  have h2 : iabs (dot w r_x) ≤ B_x * l1Norm w := by
    unfold dot l1Norm
    rw [← finSum_mul_left]
    refine Int.le_trans (iabs_finSum_le _) (finSum_le_finSum ?_)
    intro c
    rw [iabs_mul, Int.mul_comm (iabs (w c)) (iabs (r_x c))]
    exact Int.mul_le_mul_of_nonneg_right (hBx c) (iabs_nonneg (w c))
  omega

/-- Theorem 3C.4 (Composite L1 + Cauchy-Schwarz DP4A Enclosure):
    If `|r_w c| ≤ B_w` and `R_x ≥ 0` is any integer upper bound on `||w||_2 * ||r_x||_2`
    (i.e. `||w||_2^2 * ||r_x||_2^2 ≤ R_x^2`), then
    `|dot(w, x) - dot(w_mid, x_q)| ≤ B_w * ||x_q||_1 + R_x`. -/
theorem theorem3c_dp4a_l1_cs_enclosure {d : Nat}
    (w w_mid r_w x x_q r_x : Fin d → Int) (B_w R_x : Int)
    (hw : ∀ c, w c = w_mid c + r_w c)
    (hx : ∀ c, x c = x_q c + r_x c)
    (hBw : ∀ c, iabs (r_w c) ≤ B_w)
    (hRx0 : 0 ≤ R_x)
    (hRx : l2NormSq w * l2NormSq r_x ≤ R_x * R_x) :
    iabs (dot w x - dot w_mid x_q) ≤ B_w * l1Norm x_q + R_x := by
  have htri := theorem3c_dp4a_triangle_enclosure w w_mid r_w x x_q r_x hw hx
  have h1 : iabs (dot r_w x_q) ≤ B_w * l1Norm x_q := by
    unfold dot l1Norm
    rw [← finSum_mul_left]
    refine Int.le_trans (iabs_finSum_le _) (finSum_le_finSum ?_)
    intro c
    rw [iabs_mul]
    exact Int.mul_le_mul_of_nonneg_right (hBw c) (iabs_nonneg (x_q c))
  have h2 : iabs (dot w r_x) ≤ R_x :=
    iabs_le_of_sq_le hRx0 (Int.le_trans (cauchy_schwarz_int w r_x) hRx)
  omega

/-- Theorem 3C.5 (Joint Peel-k + DP4A Enclosure):
    Peeling coordinates `P` at full precision (`dot_P(w, x)`) while computing residual
    coordinates `R = !P` via DP4A (`dot_R(w_mid, x_q)`) restricts BOTH quantization error
    terms strictly to residual coordinates `R`. -/
theorem theorem3c_dp4a_peel_enclosure {d : Nat} (P : Fin d → Bool)
    (w w_mid r_w x x_q r_x : Fin d → Int)
    (hw : ∀ c, w c = w_mid c + r_w c)
    (hx : ∀ c, x c = x_q c + r_x c) :
    iabs (dot w x - (dotOn P w x + dotOn (fun c => !P c) w_mid x_q)) ≤
      iabs (dotOn (fun c => !P c) r_w x_q) + iabs (dotOn (fun c => !P c) w r_x) := by
  have hid : dot w x - (dotOn P w x + dotOn (fun c => !P c) w_mid x_q) =
      dotOn (fun c => !P c) r_w x_q + dotOn (fun c => !P c) w r_x := by
    rw [theorem3b_peel_exact_decomposition P w x]
    have hsub : dotOn P w x + dotOn (fun c => !P c) w x -
        (dotOn P w x + dotOn (fun c => !P c) w_mid x_q) =
        dotOn (fun c => !P c) w x - dotOn (fun c => !P c) w_mid x_q := by omega
    rw [hsub]
    unfold dotOn
    rw [← finSum_sub, ← finSum_add]
    apply finSum_congr
    intro c
    cases hPc : P c with
    | true => simp [hPc]
    | false =>
      simp only [hPc, Bool.not_false, ite_true]
      rw [hx c, Int.mul_add]
      have h1 : w c * x_q c - w_mid c * x_q c = r_w c * x_q c := by
        rw [hw c, Int.add_mul]; omega
      omega
  rw [hid]
  exact iabs_add_le _ _

/-! ## Section 5: Theorem 4 — Constrained Grammar-Mask Exactness -/

/-- Masked exact-leader threshold `T^M = max (max_{i ∈ M} L i) (s j)`. -/
def maskedThreshold {V : Nat} (M : Fin V → Prop) [DecidablePred M]
    (hM : ∃ k : Fin V, M k) (L s : Fin V → Int) (j : Fin V) : Int :=
  max (finMaxOn M L hM) (s j)

/-- Theorem 4.1: `T^M ≤ max_{i ∈ M} s i` (safe threshold over grammar mask `M`). -/
theorem theorem4_masked_threshold_safe {V : Nat} (M : Fin V → Prop) [DecidablePred M]
    (hM : ∃ k : Fin V, M k) (L U s : Fin V → Int) (j : Fin V) (hj : M j)
    (hBounds : ∀ i : Fin V, M i → L i ≤ s i ∧ s i ≤ U i) :
    maskedThreshold M hM L s j ≤ finMaxOn M s hM := by
  unfold maskedThreshold
  apply Int.max_le.mpr
  constructor
  · exact finMaxOn_mono M hM (fun i hi => (hBounds i hi).1)
  · exact le_finMaxOn M s hM hj

/-- Theorem 4.2: `T^M ≥ T_0^M = max_{i ∈ M} L i`, so masked survivors under `T^M` are a
    subset of masked survivors under `T_0^M` (with `≤` survivor count). -/
theorem theorem4_masked_threshold_ge_T0 {V : Nat} (M : Fin V → Prop) [DecidablePred M]
    (hM : ∃ k : Fin V, M k) (L s : Fin V → Int) (j : Fin V) :
    finMaxOn M L hM ≤ maskedThreshold M hM L s j :=
  Int.le_max_left _ _

theorem theorem4_masked_survivor_subset_T0 {V : Nat} (M : Fin V → Prop) [DecidablePred M]
    (hM : ∃ k : Fin V, M k) (L U s : Fin V → Int) (j i : Fin V)
    (hSurv : maskedThreshold M hM L s j ≤ U i) :
    finMaxOn M L hM ≤ U i :=
  Int.le_trans (theorem4_masked_threshold_ge_T0 M hM L s j) hSurv

theorem theorem4_masked_survivor_count_le_T0 {V : Nat} (M : Fin V → Prop) [DecidablePred M]
    (hM : ∃ k : Fin V, M k) (L U s : Fin V → Int) (j : Fin V) :
    finCount (fun i => M i ∧ maskedThreshold M hM L s j ≤ U i) ≤
      finCount (fun i => M i ∧ finMaxOn M L hM ≤ U i) :=
  finCount_mono _ _ (fun i ⟨hiM, hiU⟩ => ⟨hiM, theorem4_masked_survivor_subset_T0 M hM L U s j i hiU⟩)

/-- Theorem 4.3: Every masked global maximizer `i* ∈ M` survives screening (`U i* ≥ T^M`). -/
theorem theorem4_masked_maximizer_survives {V : Nat} (M : Fin V → Prop) [DecidablePred M]
    (hM : ∃ k : Fin V, M k) (L U s : Fin V → Int) (j iStar : Fin V) (hj : M j)
    (hBounds : ∀ i : Fin V, M i → L i ≤ s i ∧ s i ≤ U i)
    (hiM : M iStar) (hMax : ∀ k : Fin V, M k → s k ≤ s iStar) :
    maskedThreshold M hM L s j ≤ U iStar := by
  have hT := theorem4_masked_threshold_safe M hM L U s j hj hBounds
  have hS := finMaxOn_le M s hM (s iStar) hMax
  exact Int.le_trans (Int.le_trans hT hS) (hBounds iStar hiM).2

/-- Theorem 4.4: The lowest-index deterministic tie winner over `M` survives and equals
    the lowest-index maximizer over `{i ∈ M | U i ≥ T^M}`. -/
theorem theorem4_masked_lowest_tie_winner_preserved {V : Nat} (M : Fin V → Prop) [DecidablePred M]
    (hM : ∃ k : Fin V, M k) (L U s : Fin V → Int) (j iStar : Fin V) (hj : M j)
    (hBounds : ∀ i : Fin V, M i → L i ≤ s i ∧ s i ≤ U i) :
    IsLowestMaxOn (fun i => M i ∧ maskedThreshold M hM L s j ≤ U i) s iStar ↔
      IsLowestMaxOn M s iStar := by
  let T := maskedThreshold M hM L s j
  change IsLowestMaxOn (fun i => M i ∧ T ≤ U i) s iStar ↔ IsLowestMaxOn M s iStar
  constructor
  · intro hOn
    let gStar := argmaxLowestOn M s hM
    have hgSpec : IsLowestMaxOn M s gStar := argmaxLowestOn_spec M s hM
    have hgSurv : T ≤ U gStar :=
      theorem4_masked_maximizer_survives M hM L U s j gStar hj hBounds hgSpec.1 hgSpec.2.1
    have hgOn : IsLowestMaxOn (fun i => M i ∧ T ≤ U i) s gStar :=
      ⟨⟨hgSpec.1, hgSurv⟩, fun k hk => hgSpec.2.1 k hk.1, fun k hk hkeq => hgSpec.2.2 k hk.1 hkeq⟩
    have heq : iStar = gStar := isLowestMaxOn_unique hOn hgOn
    rw [heq]; exact hgSpec
  · intro hLow
    refine ⟨⟨hLow.1, theorem4_masked_maximizer_survives M hM L U s j iStar hj hBounds hLow.1 hLow.2.1⟩,
            ?_, ?_⟩
    · intro k hk; exact hLow.2.1 k hk.1
    · intro k hk hkeq; exact hLow.2.2 k hk.1 hkeq

/-- Executable Proof-Carrying Grammar-Masked Certified Argmax Kernel. -/
def certifiedMaskedArgmax {V : Nat} (M : Fin V → Prop) [DecidablePred M]
    (hM : ∃ k : Fin V, M k) (L U s : Fin V → Int) (j : Fin V) (hj : M j)
    (hBounds : ∀ i : Fin V, M i → L i ≤ s i ∧ s i ≤ U i) : Fin V :=
  let T := maskedThreshold M hM L s j
  let gStar := argmaxLowestOn M s hM
  let hgSpec := argmaxLowestOn_spec M s hM
  let hNonEmpty : ∃ k : Fin V, M k ∧ T ≤ U k :=
    ⟨gStar, hgSpec.1,
      theorem4_masked_maximizer_survives M hM L U s j gStar hj hBounds hgSpec.1 hgSpec.2.1⟩
  argmaxLowestOn (fun i => M i ∧ T ≤ U i) s hNonEmpty

/-- Theorem 4.5 (Executable Masked Kernel Exactness): `certifiedMaskedArgmax` returns the
    exact same `Fin V` token index as brute-force masked `argmaxLowestOn M s hM`. -/
theorem theorem4_certifiedMaskedArgmax_exact {V : Nat} (M : Fin V → Prop) [DecidablePred M]
    (hM : ∃ k : Fin V, M k) (L U s : Fin V → Int) (j : Fin V) (hj : M j)
    (hBounds : ∀ i : Fin V, M i → L i ≤ s i ∧ s i ≤ U i) :
    certifiedMaskedArgmax M hM L U s j hj hBounds = argmaxLowestOn M s hM := by
  let T := maskedThreshold M hM L s j
  let gStar := argmaxLowestOn M s hM
  have hgSpec : IsLowestMaxOn M s gStar := argmaxLowestOn_spec M s hM
  have hNonEmpty : ∃ k : Fin V, M k ∧ T ≤ U k :=
    ⟨gStar, hgSpec.1,
      theorem4_masked_maximizer_survives M hM L U s j gStar hj hBounds hgSpec.1 hgSpec.2.1⟩
  have hOn : IsLowestMaxOn (fun i => M i ∧ T ≤ U i) s
      (certifiedMaskedArgmax M hM L U s j hj hBounds) :=
    argmaxLowestOn_spec (fun i => M i ∧ T ≤ U i) s hNonEmpty
  have hLow : IsLowestMaxOn M s (certifiedMaskedArgmax M hM L U s j hj hBounds) :=
    (theorem4_masked_lowest_tie_winner_preserved M hM L U s j _ hj hBounds).mp hOn
  exact isLowestMaxOn_unique hLow hgSpec

/-! ## Section 6: End-to-End Proof-Carrying 4-Bit Peel-k + Grammar-Mask Certified Kernel -/

/-- End-to-End Soundness Corollary:
    Composing the lossless 4-bit bit-plane split + Peel-k residual radius (Theorem 3A/3B)
    with grammar-masked exact-leader screening (Theorem 4) yields an exact, zero-mismatch,
    deterministic tie-preserving LM-head kernel over `2 * dot(W_i, x)` (which is order-
    isomorphic to `dot(W_i, x)` since `2 > 0`). -/
theorem end_to_end_4bit_peel_masked_exact {V d : Nat}
    (M : Fin V → Prop) [DecidablePred M] (hM : ∃ k : Fin V, M k)
    (P : Fin d → Bool)
    (W : Fin V → Fin d → Int)
    (hW : ∀ i c, -128 ≤ W i c ∧ W i c ≤ 127)
    (x : Fin d → Int)
    (j : Fin V) (hj : M j) :
    let s : Fin V → Int := fun i => 2 * dot (W i) x
    let m : Fin V → Int := fun i =>
      2 * dotOn P (W i) x + dotOn (fun c => !P c) (fun c => midScaled2 (W i c)) x
    let R : Int := 15 * l1NormOn (fun c => !P c) x
    let L : Fin V → Int := fun i => m i - R
    let U : Fin V → Int := fun i => m i + R
    ∃ hBounds : (∀ i : Fin V, M i → L i ≤ s i ∧ s i ≤ U i),
      certifiedMaskedArgmax M hM L U s j hj hBounds = argmaxLowestOn M (fun i => dot (W i) x) hM := by
  intro s m R L U
  have hBounds : ∀ i : Fin V, M i → L i ≤ s i ∧ s i ≤ U i := by
    intro i _
    have hrad : iabs (s i - m i) ≤ R := theorem3b_peel_bitplane_sound P (W i) x (hW i)
    have hiff := (iabs_le_iff (s i - m i) R).mp hrad
    dsimp only [L, U]
    constructor <;> omega
  refine ⟨hBounds, ?_⟩
  rw [theorem4_certifiedMaskedArgmax_exact M hM L U s j hj hBounds]
  have hs : IsLowestMaxOn M (fun i => dot (W i) x) (argmaxLowestOn M s hM) := by
    have hspec := argmaxLowestOn_spec M s hM
    refine ⟨hspec.1, ?_, ?_⟩
    · intro k hk
      have hle : 2 * dot (W k) x ≤ 2 * dot (W (argmaxLowestOn M s hM)) x := hspec.2.1 k hk
      dsimp only
      omega
    · intro k hk hkeq
      dsimp only at hkeq
      apply hspec.2.2 k hk
      change 2 * dot (W k) x = 2 * dot (W (argmaxLowestOn M s hM)) x
      omega
  exact isLowestMaxOn_unique hs (argmaxLowestOn_spec M (fun i => dot (W i) x) hM)

/-- End-to-End DP4A + Grammar-Mask Soundness Corollary:
    Composing the DP4A quantized-weight + quantized-activation L1+CS enclosure (Theorem 3C.4)
    with grammar-masked exact-leader screening (Theorem 4) guarantees exact argmax and
    deterministic lowest-index tie-breaking over the unquantized scores `dot(W_i, x)`. -/
theorem end_to_end_dp4a_masked_exact {V d : Nat}
    (M : Fin V → Prop) [DecidablePred M] (hM : ∃ k : Fin V, M k)
    (W W_mid R_w : Fin V → Fin d → Int)
    (x x_q r_x : Fin d → Int)
    (B_w : Int) (R_x : Fin V → Int)
    (hW : ∀ i c, W i c = W_mid i c + R_w i c)
    (hx : ∀ c, x c = x_q c + r_x c)
    (hBw : ∀ i c, iabs (R_w i c) ≤ B_w)
    (hRx0 : ∀ i, 0 ≤ R_x i)
    (hRx : ∀ i, l2NormSq (W i) * l2NormSq r_x ≤ R_x i * R_x i)
    (j : Fin V) (hj : M j) :
    let s : Fin V → Int := fun i => dot (W i) x
    let m : Fin V → Int := fun i => dot (W_mid i) x_q
    let rad : Fin V → Int := fun i => B_w * l1Norm x_q + R_x i
    let L : Fin V → Int := fun i => m i - rad i
    let U : Fin V → Int := fun i => m i + rad i
    ∃ hBounds : (∀ i : Fin V, M i → L i ≤ s i ∧ s i ≤ U i),
      certifiedMaskedArgmax M hM L U s j hj hBounds = argmaxLowestOn M s hM := by
  intro s m rad L U
  have hBounds : ∀ i : Fin V, M i → L i ≤ s i ∧ s i ≤ U i := by
    intro i _
    have hrad : iabs (s i - m i) ≤ rad i :=
      theorem3c_dp4a_l1_cs_enclosure (W i) (W_mid i) (R_w i) x x_q r_x B_w (R_x i)
        (hW i) hx (hBw i) (hRx0 i) (hRx i)
    have hiff := (iabs_le_iff (s i - m i) (rad i)).mp hrad
    dsimp only [L, U]
    constructor <;> omega
  exact ⟨hBounds, theorem4_certifiedMaskedArgmax_exact M hM L U s j hj hBounds⟩

end ExactLeader

/-! ## Section 7: Axiom Audit (`#print axioms`) -/

#print axioms ExactLeader.theorem1_threshold_safe
#print axioms ExactLeader.theorem1_global_maximizer_survives
#print axioms ExactLeader.theorem1_lowest_tie_winner_survives
#print axioms ExactLeader.theorem1_lowest_tie_winner_preserved
#print axioms ExactLeader.theorem1_threshold_ge_T0
#print axioms ExactLeader.theorem1_survivor_subset_T0
#print axioms ExactLeader.theorem1_survivor_count_le_T0
#print axioms ExactLeader.theorem1_certifiedArgmax_exact
#print axioms ExactLeader.theorem2_signed_error_bounds
#print axioms ExactLeader.theorem2_T0_eq_leader_lb
#print axioms ExactLeader.theorem2_threshold_eq_leader_score
#print axioms ExactLeader.theorem2_discard_iff_exact_leader
#print axioms ExactLeader.theorem2_discard_iff_maxL
#print axioms ExactLeader.theorem2_margin_range
#print axioms ExactLeader.theorem2_margin_range_tight
#print axioms ExactLeader.theorem2_exact_leader_dominates_maxL
#print axioms ExactLeader.theorem3a_bitplane_range
#print axioms ExactLeader.theorem3a_bitplane_lossless
#print axioms ExactLeader.theorem3a_bitplane_unique
#print axioms ExactLeader.theorem3a_centered_reconstruction
#print axioms ExactLeader.theorem3a_centered_residual_bound
#print axioms ExactLeader.theorem3a_bitplane_dot_l1_sound
#print axioms ExactLeader.theorem3a_bitplane_dot_cs_sound
#print axioms ExactLeader.theorem3b_peel_exact_decomposition
#print axioms ExactLeader.theorem3b_peel_residual_exact
#print axioms ExactLeader.theorem3b_peel_l1_bound
#print axioms ExactLeader.theorem3b_peel_cs_bound
#print axioms ExactLeader.theorem3b_peel_strict_tightening
#print axioms ExactLeader.theorem3b_peel_bitplane_sound
#print axioms ExactLeader.theorem3c_dp4a_exact_identity
#print axioms ExactLeader.theorem3c_dp4a_triangle_enclosure
#print axioms ExactLeader.theorem3c_dp4a_l1_enclosure
#print axioms ExactLeader.theorem3c_dp4a_l1_cs_enclosure
#print axioms ExactLeader.theorem3c_dp4a_peel_enclosure
#print axioms ExactLeader.theorem4_masked_threshold_safe
#print axioms ExactLeader.theorem4_masked_survivor_count_le_T0
#print axioms ExactLeader.theorem4_masked_maximizer_survives
#print axioms ExactLeader.theorem4_masked_lowest_tie_winner_preserved
#print axioms ExactLeader.theorem4_certifiedMaskedArgmax_exact
#print axioms ExactLeader.end_to_end_4bit_peel_masked_exact
#print axioms ExactLeader.end_to_end_dp4a_masked_exact

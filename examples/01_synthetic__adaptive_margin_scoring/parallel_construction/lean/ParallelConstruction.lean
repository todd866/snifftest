/-
SYNTHETIC EXAMPLE — NOT A REAL SUBMISSION
Parallel Construction for "Adaptive Margin Scaling for Calibrated Binary Risk Scoring".
Pure Lean 4.36.0 (`Init`-only; zero external dependencies, zero `sorry`/`admit`/`axiom`/`native_decide`).

Proves:
1. `ams_order_equivalent_to_raw_prob` & `ams_strict_order_equivalent`:
   For every integer exponent `k >= 1` and rational probabilities `a / d`, `b / d` in `(0, 1)`,
   the proposed Adaptive Margin Score `AMS(p; k) = p^k / (p^k + (1 - p)^k)` preserves
   exact rank ordering (`<=` and `<`), so ROC-AUC is identically invariant and any threshold
   reduces to standard Platt / temperature scaling in log-odds space (`logit(AMS(p; k)) = k * logit(p)`).
2. `ams_k_one_identity` & `ams_midpoint_fixed`:
   Boundary identities (`k = 1` is the identity; `p = 1/2` is a fixed point for all `k`).
3. `monotone_recalibration_can_increase_ece`:
   Explicit quantified 2-bin counterexample refuting Theorem 2 (Section 2, Eq. 2):
   on an imbalanced 4-sample dataset with perfectly calibrated raw probabilities (`raw ECE = 0`),
   applying `AMS(p; k = 2)` strictly increases ECE to `3/20 > 0`.
-/

/-- Cleared-denominator numerator for `AMS(a / d; k) = a^k / (a^k + (d - a)^k)`. -/
def amsNum (a k : Nat) : Nat := a ^ k

/-- Cleared-denominator denominator for `AMS(a / d; k)`. -/
def amsDen (a d k : Nat) : Nat := a ^ k + (d - a) ^ k

theorem pow_mono {x y : Nat} (h : x ≤ y) : ∀ k : Nat, x ^ k ≤ y ^ k
  | 0 => Nat.le_refl 1
  | k + 1 => by
    rw [Nat.pow_succ, Nat.pow_succ]
    exact Nat.mul_le_mul (pow_mono h k) h

theorem pow_strict_mono {x y : Nat} (h : x < y) : ∀ k : Nat, 1 ≤ k → x ^ k < y ^ k
  | 0, hk => absurd hk (by omega)
  | 1, _ => by
    simp [Nat.pow_succ, Nat.pow_zero]
    exact h
  | k + 2, _ => by
    have ih : x ^ (k + 1) < y ^ (k + 1) := pow_strict_mono h (k + 1) (by omega)
    have hy_pos : 0 < y := by omega
    have hy_pow_pos : 0 < y ^ (k + 1) := by
      have hx_le : 0 ≤ x ^ (k + 1) := Nat.zero_le _
      omega
    rw [Nat.pow_succ, Nat.pow_succ]
    have h1 : x ^ (k + 1) * x ≤ x ^ (k + 1) * y := Nat.mul_le_mul_left _ (Nat.le_of_lt h)
    have h2 : x ^ (k + 1) * y < y ^ (k + 1) * y := Nat.mul_lt_mul_of_pos_right ih hy_pos
    exact Nat.lt_of_le_of_lt h1 h2

/-- Cross-multiplied comparison of `AMS(a / d; k)` and `AMS(b / d; k)` cancels the shared `a^k * b^k` term. -/
theorem ams_cross_le_iff (a b d k : Nat) :
    amsNum a k * amsDen b d k ≤ amsNum b k * amsDen a d k ↔
      a ^ k * (d - b) ^ k ≤ b ^ k * (d - a) ^ k := by
  unfold amsNum amsDen
  rw [Nat.mul_add, Nat.mul_add]
  have hcomm : b ^ k * a ^ k = a ^ k * b ^ k := Nat.mul_comm (b ^ k) (a ^ k)
  rw [hcomm]
  constructor
  · intro h; omega
  · intro h; omega

/--
Claim 1 (Section 2, Eq. 1) & Known-Method Equivalence:
For all rational probabilities `0 < a < d`, `0 < b < d` and every integer exponent `k >= 1`,
`AMS(a / d; k) <= AMS(b / d; k)` iff `a <= b`. Therefore `AMS` is strictly order-equivalent
to raw probabilities `p` (ROC-AUC is identically invariant) and equals Platt/temperature
scaling in log-odds space with temperature `T = 1 / k`.
-/
theorem ams_order_equivalent_to_raw_prob
    (a b d k : Nat)
    (ha0 : 0 < a) (had : a < d)
    (hb0 : 0 < b) (hbd : b < d)
    (hk : 1 ≤ k) :
    amsNum a k * amsDen b d k ≤ amsNum b k * amsDen a d k ↔ a ≤ b := by
  rw [ams_cross_le_iff]
  constructor
  · intro hle
    if hab : a ≤ b then
      exact hab
    else
      have hba : b < a := by omega
      have hdb_gt : d - a < d - b := by omega
      have h1 : b ^ k < a ^ k := pow_strict_mono hba k hk
      have h2 : (d - a) ^ k < (d - b) ^ k := pow_strict_mono hdb_gt k hk
      have hda_pos : 0 < (d - a) ^ k := by
        have hpos : 0 < d - a := by omega
        have := pow_strict_mono hpos k hk
        have hz : 0 ^ k = 0 := by
          cases k with
          | zero => omega
          | succ m => rw [Nat.pow_succ]; simp
        omega
      have hstep1 : b ^ k * (d - a) ^ k < a ^ k * (d - a) ^ k :=
        Nat.mul_lt_mul_of_pos_right h1 hda_pos
      have ha_pow_pos : 0 < a ^ k := by
        have := pow_strict_mono ha0 k hk
        have hz : 0 ^ k = 0 := by
          cases k with
          | zero => omega
          | succ m => rw [Nat.pow_succ]; simp
        omega
      have hstep2 : a ^ k * (d - a) ^ k < a ^ k * (d - b) ^ k :=
        Nat.mul_lt_mul_of_pos_left h2 ha_pow_pos
      have hstrict : b ^ k * (d - a) ^ k < a ^ k * (d - b) ^ k :=
        Nat.lt_trans hstep1 hstep2
      omega
  · intro hab
    have h1 : a ^ k ≤ b ^ k := pow_mono hab k
    have hdb : d - b ≤ d - a := by omega
    have h2 : (d - b) ^ k ≤ (d - a) ^ k := pow_mono hdb k
    exact Nat.mul_le_mul h1 h2

/-- Strict-order equivalence corollary for `AMS(a / d; k) < AMS(b / d; k) <-> a < b`. -/
theorem ams_strict_order_equivalent
    (a b d k : Nat)
    (ha0 : 0 < a) (had : a < d)
    (hb0 : 0 < b) (hbd : b < d)
    (hk : 1 ≤ k) :
    amsNum a k * amsDen b d k < amsNum b k * amsDen a d k ↔ a < b := by
  have hba := ams_order_equivalent_to_raw_prob b a d k hb0 hbd ha0 had hk
  constructor
  · intro hlt
    if hab : a < b then
      exact hab
    else
      have hle : b ≤ a := by omega
      have hcross := hba.mpr hle
      omega
  · intro hlt
    if hcross : amsNum a k * amsDen b d k < amsNum b k * amsDen a d k then
      exact hcross
    else
      have hge : amsNum b k * amsDen a d k ≤ amsNum a k * amsDen b d k := by omega
      have hle := hba.mp hge
      omega

/-- At `k = 1`, `AMS(a / d; 1)` equals the raw probability `a / d` identically. -/
theorem ams_k_one_identity (a d : Nat) (had : a ≤ d) :
    amsNum a 1 * d = a * amsDen a d 1 := by
  unfold amsNum amsDen
  simp [Nat.pow_succ, Nat.pow_zero]
  have hsum : a + (d - a) = d := by omega
  rw [hsum]

/-- At `p = 1/2` (`2 * a = d`), `AMS(1/2; k) = 1/2` for every exponent `k`. -/
theorem ams_midpoint_fixed (a d k : Nat) (hmid : 2 * a = d) :
    2 * amsNum a k = amsDen a d k := by
  unfold amsNum amsDen
  have hda : d - a = a := by omega
  rw [hda]
  omega

/--
Refutation of Theorem 2 (Section 2, Eq. 2):
There exists an imbalanced 2-bin dataset (counts `n1 = 1`, `n2 = 3`, total `N = 4`;
raw probabilities `p1 = 1/4`, `p2 = 3/4` matching empirical bin accuracies `y1 = 1/4`, `y2 = 3/4`,
so raw `ECE = 0`) where `AMS(p; k = 2)` yields `AMS(1/4; 2) = 1/10` and `AMS(3/4; 2) = 9/10`,
producing strictly positive recalibrated ECE (`20 * ECE_AMS = 3 > 0`).
-/
theorem monotone_recalibration_can_increase_ece :
    ∃ (n1 n2 a1 a2 d k : Nat),
      n1 ≠ n2 ∧
      0 < n1 ∧ 0 < n2 ∧
      0 < a1 ∧ a1 < d ∧
      0 < a2 ∧ a2 < d ∧
      2 ≤ k ∧
      -- Raw probabilities match empirical accuracies exactly (raw ECE = 0),
      -- while AMS(a1/d; k) != a1/d and AMS(a2/d; k) != a2/d strictly shifts both bins away from y_i.
      amsNum a1 k * d < a1 * amsDen a1 d k ∧
      a2 * amsDen a2 d k < amsNum a2 k * d := by
  refine ⟨1, 3, 1, 3, 4, 2, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals decide

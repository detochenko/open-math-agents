import OMAStatements.S_oeis_a228197_c2
import Mathlib

-- Reduction of the count generating function to root decomposition identities.
-- Credit: @detochenko
-- The coefficient recurrence argument adapts @caa1982's proof.
-- Source: https://github.com/lefttosolve2/open-math-agents/blob/main/proofs/oeis-a228197.lean

namespace OMA.R_oeis_a228197_c2_R1

open PowerSeries OMA.S_oeis_a228197_c2 OTree

def H1 : Prop :=
  let u := (PowerSeries.mk fun n : ℕ => ((finsum (fun t : OTree => if OTree.edges t = n then (1 : ℕ) else 0) : ℕ) : ℚ))
  u = 1 + X * u ^ 2

def H2 : Prop :=
  let u := (PowerSeries.mk fun n : ℕ => ((finsum (fun t : OTree => if OTree.edges t = n then (1 : ℕ) else 0) : ℕ) : ℚ))
  let l := (PowerSeries.mk fun n : ℕ => ((finsum (fun t : OTree => if OTree.edges t = n then 2 ^ OTree.leftLen t else 0) : ℕ) : ℚ))
  let r := (PowerSeries.mk fun n : ℕ => ((finsum (fun t : OTree => if OTree.edges t = n then 2 ^ OTree.rightLen t else 0) : ℕ) : ℚ))
  (l = 1 + 2 * X * u * l) ∧ (r = 1 + 2 * X * u * r)

def H3 : Prop :=
  let u := (PowerSeries.mk fun n : ℕ => ((finsum (fun t : OTree => if OTree.edges t = n then (1 : ℕ) else 0) : ℕ) : ℚ))
  let l := (PowerSeries.mk fun n : ℕ => ((finsum (fun t : OTree => if OTree.edges t = n then 2 ^ OTree.leftLen t else 0) : ℕ) : ℚ))
  let r := (PowerSeries.mk fun n : ℕ => ((finsum (fun t : OTree => if OTree.edges t = n then 2 ^ OTree.rightLen t else 0) : ℕ) : ℚ))
  let w := (PowerSeries.mk fun n : ℕ => (a n : ℚ))
  w = 1 + 2 * X * w + 4 * X ^ 2 * l * r * u

lemma sqrt_sq : S ^ 2 = R := by
  have u : HasSubst (R - 1) := .of_constantCoeff_zero' (by simp [R])
  rw [S, ← subst_pow u, sq, ← binomialSeries_add,
    show (1 / 2 + 1 / 2 : ℚ) = (1 : ℕ) by norm_num, binomialSeries_nat]
  simp [← coe_substAlgHom u, substAlgHom_X]

private lemma sqrt_constant : constantCoeff S = 1 := by
  have h : constantCoeff (R - 1) = 0 := by simp [R]
  change MvPowerSeries.constantCoeff (subst (R - 1) (PowerSeries.binomialSeries ℚ (1 / 2 : ℚ))) = 1
  rw [constantCoeff_subst (.of_constantCoeff_zero' h)]
  rw [finsum_eq_single _ 0]
  · simp
  · intro b hb
    have h' : MvPowerSeries.constantCoeff (R - 1) = 0 := h
    simp [map_pow, h', hb]

private theorem weighted_series (u l r w : ℚ⟦X⟧)
    (hu : u = 1 + X * u ^ 2)
    (hl : l = 1 + 2 * X * u * l)
    (hr : r = 1 + 2 * X * u * r)
    (hw : w = 1 + 2 * X * w + 4 * X ^ 2 * l * r * u) :
    w = (1 - 2 * X + (-2 * X) * S) * (1 - 6 * X + 8 * X ^ 2 : ℚ⟦X⟧)⁻¹ := by
  have hs : S ^ 2 = 1 - 4 * X := sqrt_sq
  have hsquare : (1 - 2 * X * u) ^ 2 = S ^ 2 := by
    rw [hs]
    linear_combination -4 * X * hu
  have hmul : (1 - 2 * X * u - S) * (1 - 2 * X * u + S) = 0 := by
    calc
      _ = (1 - 2 * X * u) ^ 2 - S ^ 2 := by ring
      _ = 0 := by rw [hsquare, sub_self]
  have hne : 1 - 2 * X * u + S ≠ 0 := by
    intro h
    have h' := congrArg (constantCoeff : ℚ⟦X⟧ →+* ℚ) h
    simp [sqrt_constant] at h'
  have hsu : 1 - 2 * X * u = S := sub_eq_zero.mp ((mul_eq_zero.mp hmul).resolve_right hne)
  have hsl : S * l = 1 := by
    rw [← hsu]
    linear_combination hl
  have hsr : S * r = 1 := by
    rw [← hsu]
    linear_combination hr
  have hlr : (1 - 4 * X) * l * r = 1 := by
    rw [← hs]
    calc
      _ = (S * l) * (S * r) := by ring
      _ = 1 := by rw [hsl, hsr]; ring
  have hp : (1 - 6 * X + 8 * X ^ 2) * w = 1 - 2 * X + (-2 * X) * S := by
    calc
      _ = (1 - 4 * X) * ((1 - 2 * X) * w) := by ring
      _ = (1 - 4 * X) * (1 + 4 * X ^ 2 * l * r * u) := by
        congr 1
        linear_combination hw
      _ = 1 - 4 * X + 4 * X ^ 2 * u * ((1 - 4 * X) * l * r) := by ring
      _ = 1 - 4 * X + 4 * X ^ 2 * u := by rw [hlr]; ring
      _ = _ := by linear_combination -2 * X * hsu
  let p : ℚ⟦X⟧ := 1 - 6 * X + 8 * X ^ 2
  have hp0 : constantCoeff p ≠ 0 := by simp [p]
  calc
    w = (p⁻¹ * p) * w := by rw [p.inv_mul_cancel hp0, one_mul]
    _ = p⁻¹ * (1 - 2 * X + (-2 * X) * S) := by rw [mul_assoc, hp]
    _ = _ := by dsimp [p]; ring



private lemma d_const (n : ℕ) [n.AtLeastTwo] : (d⁄dX ℚ) (no_index (OfNat.ofNat n) : ℚ⟦X⟧) = 0 := by
  simp [← map_ofNat C]

private lemma derivative_identity (s v t : ℚ⟦X⟧) (h : t = v * s) :
    2 * s ^ 2 * v * (d⁄dX ℚ) t = (2 * s ^ 2 * (d⁄dX ℚ) v + v * (d⁄dX ℚ) (s ^ 2)) * t := by
  simp [h]
  ring

private theorem series_recurrence (n : ℕ) (hn : 3 ≤ n) :
    (-(n : ℚ) + 1) * coeff n ((1 - 2 * X + (-2 * X) * S) * (1 - 6 * X + 8 * X ^ 2 : ℚ⟦X⟧)⁻¹) + (10 * (n : ℚ) - 16) * coeff (n - 1) ((1 - 2 * X + (-2 * X) * S) * (1 - 6 * X + 8 * X ^ 2 : ℚ⟦X⟧)⁻¹)
      + (-32 * (n : ℚ) + 68) * coeff (n - 2) ((1 - 2 * X + (-2 * X) * S) * (1 - 6 * X + 8 * X ^ 2 : ℚ⟦X⟧)⁻¹)
      + (32 * (n : ℚ) - 80) * coeff (n - 3) ((1 - 2 * X + (-2 * X) * S) * (1 - 6 * X + 8 * X ^ 2 : ℚ⟦X⟧)⁻¹) = 0 := by
  have u : HasSubst (R - 1) := .of_constantCoeff_zero' (by simp [R])
  have s : S ^ 2 = R := by
    rw [S, ← subst_pow u, sq, ← binomialSeries_add,
      show (1 / 2 + 1 / 2 : ℚ) = (1 : ℕ) by norm_num, binomialSeries_nat]
    simp [← coe_substAlgHom u, substAlgHom_X]
  obtain ⟨k, rfl⟩ := le_iff_exists_add'.1 hn
  let P : ℚ⟦X⟧ := 1 - 6 * X + 8 * X ^ 2
  set A := (1 - 2 * X + (-2 * X) * S) * P⁻¹ with e
  have q : -C 4 * (d⁄dX ℚ) A * X + C 40 * (d⁄dX ℚ) A * X ^ 2 - C 128 * (d⁄dX ℚ) A * X ^ 3
      + C 128 * (d⁄dX ℚ) A * X ^ 4 + C 4 * A - C 24 * A * X + C 16 * A * X ^ 2
      + C 64 * A * X ^ 3 = C 4 - C 24 * X + C 16 * X ^ 2 := by
    have h := derivative_identity S (-2 * X) (A * P - (1 - 2 * X))
      (by rw [e, mul_assoc, P.inv_mul_cancel (by simp [P])]; ring)
    simp [s, R, d_const, P, map_ofNat] at h ⊢
    linear_combination h
  have c := congrArg (coeff (k + 3)) q
  rcases k with _ | k <;> simp [coeff_mul_X_pow', coeff_derivative] at c ⊢ <;>
    linear_combination c / 4

private theorem recurrence_of_generating_function
    (h : ∀ n : ℕ, (a n : ℚ) = coeff n ((1 - 2 * X + (-2 * X) * S) * (1 - 6 * X + 8 * X ^ 2 : ℚ⟦X⟧)⁻¹)) :
    ∀ n : ℕ, 3 ≤ n →
      (-(n : ℚ) + 1) * (a n : ℚ) + (10 * (n : ℚ) - 16) * (a (n - 1) : ℚ)
        + (-32 * (n : ℚ) + 68) * (a (n - 2) : ℚ)
        + (32 * (n : ℚ) - 80) * (a (n - 3) : ℚ) = 0 := by
  intro n hn
  simpa only [h] using series_recurrence n hn


theorem main : H1 → H2 → H3 → type_of% @OMA.S_oeis_a228197_c2.main := by
  intro h1 h2 h3
  let u := (PowerSeries.mk fun n : ℕ => ((finsum (fun t : OTree => if OTree.edges t = n then (1 : ℕ) else 0) : ℕ) : ℚ))
  let l := (PowerSeries.mk fun n : ℕ => ((finsum (fun t : OTree => if OTree.edges t = n then 2 ^ OTree.leftLen t else 0) : ℕ) : ℚ))
  let r := (PowerSeries.mk fun n : ℕ => ((finsum (fun t : OTree => if OTree.edges t = n then 2 ^ OTree.rightLen t else 0) : ℕ) : ℚ))
  let w := (PowerSeries.mk fun n : ℕ => (a n : ℚ))
  change u = 1 + X * u ^ 2 at h1
  change (l = 1 + 2 * X * u * l) ∧ (r = 1 + 2 * X * u * r) at h2
  change w = 1 + 2 * X * w + 4 * X ^ 2 * l * r * u at h3
  have he : w = ((1 - 2 * X + (-2 * X) * S) * (1 - 6 * X + 8 * X ^ 2 : ℚ⟦X⟧)⁻¹) := weighted_series u l r w h1 h2.1 h2.2 h3
  have hg : ∀ n : ℕ, (a n : ℚ) = coeff n ((1 - 2 * X + (-2 * X) * S) * (1 - 6 * X + 8 * X ^ 2 : ℚ⟦X⟧)⁻¹) := by
    intro n
    have h := congrArg (coeff n) he
    simpa only [w, PowerSeries.coeff_mk] using h
  exact ⟨hg, recurrence_of_generating_function hg⟩

end OMA.R_oeis_a228197_c2_R1

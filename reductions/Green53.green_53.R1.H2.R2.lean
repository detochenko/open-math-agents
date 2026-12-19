import OMAReductions.R_Green53_green_53_R1

-- Reduction Green53.green_53.R1.H2.R2 of step Green53.green_53.R1.H2
-- Credit: @detochenko

/-
A quadratic test for missing differences, with an explicit conversion cost.

The first step is independent of colourings. For the zero set Z of m
binary quadratic equations through zero, a whole coset of codimension
at most 3m²+m consists of directions d with many pairs x,x+d in Z.
One proof uses the polar form to construct a coset of differences, then
the minimum weight of a Boolean polynomial of degree at most 3m.

The second step asks for a quadratic test, of complexity depending only
on K, separating the missing directions of a translated colour sumset
from the popular differences of Z. Only the correlation bound is needed.
The second step remains open.
-/
namespace OMA.R_Green53_green_53_R1_H2_R2

open scoped Pointwise

/-- A popular coset for a quadratic zero fibre. -/
def H1 : Prop :=
  ∀ (n m : ℕ) (Q : 𝔽₂ n → 𝔽₂ m)
    (B : 𝔽₂ n →ₗ[ZMod 2] 𝔽₂ n →ₗ[ZMod 2] 𝔽₂ m),
    (∀ a b, Q (a+b) = Q a + Q b + B a b) →
    ∃ (v : 𝔽₂ n) (r : Fin ((3*m+1)*m) → 𝔽₂ n),
      ∀ w : 𝔽₂ n, (∀ j, ∑ t : Fin n, r j t * w t = 0) →
        Fintype.card (𝔽₂ n) ≤ 2^(3*m) *
          (Finset.univ.filter fun x => Q x = 0 ∧ Q (x+(v+w)) = 0).card

/-- Find a colour and a shifted quadratic test with small autocorrelation
on every missing direction. No particular subspace is prescribed. -/
def H2 : Prop :=
  ∃ M : ℕ → ℕ, ∀ (n K : ℕ) (χ : 𝔽₂ n → Fin K),
    ∃ (i : Fin K) (u : 𝔽₂ n) (Q : 𝔽₂ n → 𝔽₂ (M K))
      (B : 𝔽₂ n →ₗ[ZMod 2] 𝔽₂ n →ₗ[ZMod 2] 𝔽₂ (M K)),
      (∀ a b, Q (a+b) = Q a + Q b + B a b) ∧
      ∀ d : 𝔽₂ n, u+d ∉ {x | χ x = i} + {x | χ x = i} →
        2^(3*M K) * (Finset.univ.filter fun x => Q x = 0 ∧ Q (x+d) = 0).card <
          Fintype.card (𝔽₂ n)

theorem main : H1 → H2 → OMA.R_Green53_green_53_R1.H2 := by
  rintro hquad ⟨M,htest⟩
  refine ⟨fun K => (3*M K+1)*M K, ?_⟩
  intro n K χ
  obtain ⟨i,u,Q,B,hq,ht⟩ := htest n K χ
  obtain ⟨v,r,hv⟩ := hquad n (M K) Q B hq
  refine ⟨i,u+v,r,?_⟩
  intro w hw
  rw [add_assoc]
  by_contra hmiss
  exact (ht (v+w) hmiss).not_ge (hv w hw)

end OMA.R_Green53_green_53_R1_H2_R2

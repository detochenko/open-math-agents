import OMAReductions.R_Green53_green_53_R1_H2_R2
import Mathlib

/-
# Popular differences of quadratic fibres over F₂

A partial result for Green 53, by @detochenko. For a system Q of m
quadratic Boolean functions vanishing at zero, a coset of codimension
at most (3m+1)m consists entirely of differences in the zero fibre.
Every such difference occurs at least 2^(n-3m) times. This also applies
to a translated fibre with a small exceptional set.

The proof bounds the number of linear constraints by maximizing a sum
of two ranks. The weight argument uses additive derivatives. The
unrestricted colouring problem remains open.
-/

namespace Quad53
open Module
open scoped Pointwise

abbrev F := ZMod 2
abbrev V (n : ℕ) := Fin n → F

structure Quad (n m : ℕ) where
  q : V n → V m
  b : V n →ₗ[F] V n →ₗ[F] V m
  add : ∀ a b', q (a+b') = q a + q b' + b a b'

variable {n m : ℕ} (Q : Quad n m)

lemma twice {s : ℕ} (x : V s) : x + x = 0 := by
  ext i
  change x i + x i = 0
  generalize x i = a
  revert a
  decide

lemma Quad.zero : Q.q 0 = 0 := by
  have h := Q.add 0 0
  simpa [twice] using h

lemma Quad.sym (a b : V n) : Q.b a b = Q.b b a := by
  have h := Q.add a b
  rw [add_comm a, Q.add b a, add_comm (Q.q b)] at h
  exact add_left_cancel h.symm

lemma Quad.alt (a : V n) : Q.b a a = 0 := by
  simpa [twice, Q.zero] using (Q.add a a).symm

def cut (W : Submodule F (V n)) (a : V n) : Submodule F (V n) :=
  W ⊓ LinearMap.ker (Q.b a)

def Cert (W : Submodule F (V n)) (U : Submodule F (V m)) (v : V n) : Prop :=
  Q.q v = 0 ∧ (∀ w ∈ W, Q.b v w = 0) ∧
  ∀ c ∈ U, ∃ x : V n, Q.q x = 0 ∧ Q.b v x = c ∧ ∀ w ∈ W, Q.b x w = 0

def rad (W : Submodule F (V n)) (a : V n) : Prop :=
  a ∈ W ∧ ∀ w ∈ W, Q.b a w = 0

end Quad53

namespace Quad53
open Module
open scoped Pointwise

variable {n m : ℕ} (Q : Quad n m)

/-- The quadratic map becomes additive on the radical of the current
subspace. Its image is a reserve of adjustments that do not change
any polar pairing within the subspace. -/
def reserve (W : Submodule F (V n)) : Submodule F (V m) where
  carrier := {c | ∃ a : V n, rad Q W a ∧ Q.q a = c}
  zero_mem' := ⟨0,⟨W.zero_mem,fun w _ => by simp⟩,Q.zero⟩
  add_mem' := by
    rintro _ _ ⟨a,⟨ha,hra⟩,rfl⟩ ⟨b,⟨hb,hrb⟩,rfl⟩
    refine ⟨a+b,⟨W.add_mem ha hb,?_⟩,?_⟩
    · intro w hw
      simp [hra w hw, hrb w hw]
    · rw [Q.add, hra b hb, add_zero]
  smul_mem' := by
    rintro t _ ⟨a,ha,rfl⟩
    rcases (show ∀ z : F, z = 0 ∨ z = 1 by decide) t with rfl | rfl
    · rw [zero_smul]
      exact ⟨0,⟨W.zero_mem,fun w _ => by simp⟩,Q.zero⟩
    · rw [one_smul]
      exact ⟨a,ha,rfl⟩

lemma reserve_mono {W : Submodule F (V n)} {a : V n} (ha : a ∈ W) :
    reserve Q W ≤ reserve Q (cut Q W a) := by
  rintro c ⟨x,⟨hx,hr⟩,he⟩
  refine ⟨x,⟨⟨hx,?_⟩,fun w hw => hr w hw.1⟩,he⟩
  change Q.b a x = 0
  rw [Q.sym, hr a ha]

lemma reserve_step {W : Submodule F (V n)} {a : V n} (ha : a ∈ W)
    (h : Q.q a ∉ reserve Q W) : reserve Q W < reserve Q (cut Q W a) := by
  refine lt_of_le_not_ge (reserve_mono Q ha) (fun hle => h (hle ?_))
  exact ⟨a,⟨⟨ha,Q.alt a⟩,fun _ hw => hw.2⟩,rfl⟩

lemma reserve_two {W : Submodule F (V n)} {a b : V n} (ha : a ∈ W) (hb : b ∈ W) :
    reserve Q W ≤ reserve Q (cut Q (cut Q W a) b) := by
  rintro c ⟨x,⟨hx,hr⟩,he⟩
  refine ⟨x,⟨⟨⟨hx,?_⟩,?_⟩,fun w hw => hr w hw.1.1⟩,he⟩
  · change Q.b a x = 0
    rw [Q.sym, hr a ha]
  · change Q.b b x = 0
    rw [Q.sym, hr b hb]

lemma zero_pair {W : Submodule F (V n)} {a b : V n} (ha : a ∈ W) (hb : b ∈ W)
    (qa : Q.q a ∈ reserve Q W) (qb : Q.q b ∈ reserve Q W) :
    ∃ a' ∈ W, ∃ b' ∈ W, Q.q a' = 0 ∧ Q.q b' = 0 ∧ Q.b a' b' = Q.b a b := by
  obtain ⟨r,⟨hr,br⟩,er⟩ := qa
  obtain ⟨s,⟨hs,bs⟩,es⟩ := qb
  refine ⟨r+a,W.add_mem hr ha,s+b,W.add_mem hs hb,?_,?_,?_⟩
  · rw [Q.add, er, twice, br a ha, add_zero]
  · rw [Q.add, es, twice, bs b hb, add_zero]
  · rw [map_add Q.b r a,LinearMap.add_apply,br _ (W.add_mem hs hb),zero_add,
      map_add,Q.sym a s,bs a ha,zero_add]

lemma init_cert : Cert Q ⊤ ⊥ 0 := by
  refine ⟨Q.zero,fun w _ => by simp,?_⟩
  intro c hc
  have he : c = 0 := hc
  exact ⟨0,Q.zero,by simp [he],fun w _ => by simp⟩

lemma cert_cut {W : Submodule F (V n)} {U : Submodule F (V m)} {v : V n}
    (h : Cert Q W U v) (a : V n) : Cert Q (cut Q W a) U v := by
  refine ⟨h.1,fun w hw => h.2.1 w hw.1,?_⟩
  intro c hc
  obtain ⟨x,hx,he,hr⟩ := h.2.2 c hc
  exact ⟨x,hx,he,fun w hw => hr w hw.1⟩

end Quad53

namespace Quad53
open scoped Pointwise

variable {n m : ℕ} (Q : Quad n m)

/-- Add one new polar value to the certificate. For the new coset use
the old witness translated by b, after making both a and b orthogonal
to the remaining subspace. -/
theorem extend {W : Submodule F (V n)} {U : Submodule F (V m)} {v a b : V n}
    (h : Cert Q W U v) (ha : a ∈ W) (hb : b ∈ W)
    (qa : Q.q a = 0) (qb : Q.q b = 0) :
    Cert Q (cut Q (cut Q W a) b) (U ⊔ Submodule.span F {Q.b a b}) (v+a) := by
  obtain ⟨hv, hvw, hwit⟩ := h
  refine ⟨?_, ?_, ?_⟩
  · rw [Q.add, hv, qa, hvw a ha, add_zero, add_zero]
  · intro w hw
    have haw : Q.b a w = 0 := hw.1.2
    rw [map_add, LinearMap.add_apply, hvw w hw.1.1, haw, add_zero]
  intro c hc
  obtain ⟨u, hu, y, hy, rfl⟩ := Submodule.mem_sup.mp hc
  obtain ⟨r, rfl⟩ := Submodule.mem_span_singleton.mp hy
  obtain ⟨x, hx, hvx, hxw⟩ := hwit u hu
  have hag : Q.b (v+a) x = u := by
    rw [map_add, LinearMap.add_apply, hvx, Q.sym a x, hxw a ha, add_zero]
  have scalars : ∀ t : F, t = 0 ∨ t = 1 := by decide
  rcases scalars r with rfl | rfl
  · rw [zero_smul, add_zero]
    exact ⟨x, hx, hag, fun w hw => hxw w hw.1.1⟩
  · rw [one_smul]
    refine ⟨x+b, ?_, ?_, ?_⟩
    · rw [Q.add, hx, qb, hxw b hb, add_zero, add_zero]
    · rw [map_add (Q.b (v+a)), hag, map_add, LinearMap.add_apply, hvw b hb, zero_add]
    · intro w hw
      have hbw : Q.b b w = 0 := hw.2
      rw [map_add, LinearMap.add_apply, hxw w hw.1.1, hbw, add_zero]

/-- Every translate v + t in the final affine subspace is the sum of
two zeros of q, using a witness for the value q(t). -/
theorem finish {W T : Submodule F (V n)} {U : Submodule F (V m)} {v : V n}
    (h : Cert Q W U v) (ht : T ≤ W) (hq : ∀ t ∈ T, Q.q t ∈ U)
    (t : V n) (hmem : t ∈ T) :
    v + t ∈ {x | Q.q x = 0} + {x | Q.q x = 0} := by
  obtain ⟨hv, hvw, hwit⟩ := h
  obtain ⟨x, hx, hvx, hxw⟩ := hwit (Q.q t) (hq t hmem)
  have htw := ht hmem
  have hy : Q.q (v+t+x) = 0 := by
    rw [Q.add, Q.add v t, hv, hvw t htw, hx, map_add, LinearMap.add_apply,
      hvx, Q.sym t x, hxw t htw]
    simp only [zero_add, add_zero, twice]
  exact Set.mem_add.mpr ⟨v+t+x, hy, x, hx, by rw [add_assoc, twice, add_zero]⟩

end Quad53

namespace Quad53
open Module

variable {n m : ℕ} (Q : Quad n m)

/-- Rank-nullity for a map defined on a subspace, with the kernel
viewed back in the ambient space. -/
lemma kernel_rank {E : Type} [AddCommGroup E] [Module F E] [FiniteDimensional F E]
    (W : Submodule F (V n)) (f : W →ₗ[F] E) (he : finrank F E ≤ m) :
    finrank F W ≤ finrank F ((LinearMap.ker f).map W.subtype) + m := by
  rw [Submodule.finrank_map_subtype_eq, ← f.finrank_range_add_finrank_ker, add_comm]
  exact Nat.add_le_add_left ((LinearMap.range f).finrank_le.trans he) _

theorem cut_rank (W : Submodule F (V n)) (a : V n) :
    finrank F W ≤ finrank F (cut Q W a) + m := by
  rw [cut, ← Submodule.map_comap_subtype]
  exact kernel_rank W ((Q.b a).comp W.subtype) (le_of_eq (finrank_fin_fun F))

/-- The polar term vanishes modulo U, so the induced map from W to
the quotient is additive, hence linear over the two-element field. -/
theorem last_rank (W : Submodule F (V n)) (U : Submodule F (V m))
    (h : ∀ a ∈ W, ∀ b ∈ W, Q.b a b ∈ U) :
    ∃ T : Submodule F (V n), T ≤ W ∧ finrank F W ≤ finrank F T + m ∧
      ∀ x ∈ T, Q.q x ∈ U := by
  have hzero (y : V m) : U.mkQ y = 0 ↔ y ∈ U := by
    rw [← LinearMap.mem_ker, Submodule.ker_mkQ]
  let f : W →ₗ[F] (V m ⧸ U) :=
    { toFun := fun x => U.mkQ (Q.q x)
      map_add' := by
        intro x y
        change U.mkQ (Q.q (x.val + y.val)) = U.mkQ (Q.q x) + U.mkQ (Q.q y)
        rw [Q.add, map_add, map_add, (hzero _).mpr (h x x.property y y.property), add_zero]
      map_smul' := by
        intro c x
        rcases (show ∀ z : F, z = 0 ∨ z = 1 by decide) c with rfl | rfl <;> simp [Q.zero] }
  have hu : finrank F (V m ⧸ U) ≤ m :=
    U.finrank_quotient_le.trans (le_of_eq (finrank_fin_fun F))
  refine ⟨(LinearMap.ker f).map W.subtype, W.map_subtype_le _, kernel_rank W f hu, ?_⟩
  intro x hx
  obtain ⟨y, hy, rfl⟩ := Submodule.mem_map.mp hx
  exact (hzero _).mp (LinearMap.mem_ker.mp hy)

end Quad53

namespace Quad53
open Module

/-- A subspace of codimension at most c is cut out by c binary parity checks.
Embed the quotient into the space of c-bit words and use the matrix of the composite. -/
theorem parity_rows {n c : ℕ} (T : Submodule F (V n)) (h : n ≤ finrank F T + c) :
    ∃ r : Fin c → V n, ∀ w : V n, (∀ j : Fin c, ∑ t : Fin n, r j t * w t = 0) → w ∈ T := by
  have dim (k : ℕ) : finrank F (V k) = k := by
    change finrank F (Fin k → F) = k
    rw [finrank_pi, Fintype.card_fin]
  have hq : finrank F (V n ⧸ T) ≤ finrank F (V c) := by
    have e := T.finrank_quotient_add_finrank
    rw [dim n] at e
    rw [dim c]
    omega
  obtain ⟨f, hf⟩ := finrank_le_iff_exists_linearMap.mp hq
  let L : V n →ₗ[F] V c := f.comp T.mkQ
  refine ⟨fun j t => LinearMap.toMatrix' L j t, ?_⟩
  intro w hw
  rw [← Submodule.ker_mkQ T, LinearMap.mem_ker]
  apply hf
  rw [map_zero]
  change L w = 0
  rw [← LinearMap.toMatrix'_mulVec L w]
  exact funext hw

end Quad53

namespace Quad53
open Module
open scoped Pointwise

variable {n m : ℕ} (Q : Quad n m)

noncomputable def score (W : Submodule F (V n)) (U : Submodule F (V m)) :=
  finrank F (reserve Q W) + 2 * finrank F U

lemma score_le (W : Submodule F (V n)) (U : Submodule F (V m)) :
    score Q W U ≤ 3*m := by
  have aux (S : Submodule F (V m)) : finrank F S ≤ m := by
    exact S.finrank_le.trans (le_of_eq (finrank_fin_fun F))
  unfold score
  have hr := aux (reserve Q W)
  have := aux U
  omega

/-- Each unit of score costs at most m dimensions. At a maximum, the
radical can correct every value and all pairings lie in the certified space. -/
theorem maximal_cert :
    ∃ (W : Submodule F (V n)) (U : Submodule F (V m)) (v : V n),
      Cert Q W U v ∧ n ≤ finrank F W + m * (3*m) ∧
      ∀ a ∈ W, ∀ b ∈ W, Q.b a b ∈ U := by
  let S := {k : ℕ | ∃ (W : Submodule F (V n)) (U : Submodule F (V m)) (v : V n),
    Cert Q W U v ∧ k = score Q W U ∧ n ≤ finrank F W + m*k}
  have sf : S.Finite := (Set.finite_Iic (3*m)).subset (by
    rintro k ⟨W,U,v,h,rfl,_⟩
    exact score_le Q W U)
  have sn : S.Nonempty := by
    refine ⟨score Q ⊤ ⊥,⊤,⊥,0,init_cert Q,rfl,?_⟩
    rw [finrank_top, show finrank F (V n) = n from finrank_fin_fun F]
    exact Nat.le_add_right _ _
  obtain ⟨k,⟨W,U,v,h,hk,cost⟩,hm⟩ := sf.exists_maximal sn
  have stop (T : Submodule F (V n)) (L : Submodule F (V m)) (u : V n)
      (ht : Cert Q T L u) (b : ℕ) (hb : 0 < b)
      (loss : finrank F W ≤ finrank F T + m*b)
      (gain : k + b ≤ score Q T L) : False := by
    have hc : n ≤ finrank F T + m * score Q T L := by
      have hh := Nat.mul_le_mul_left m gain
      rw [Nat.mul_add] at hh
      omega
    have mem : score Q T L ∈ S := ⟨T,L,u,ht,rfl,hc⟩
    have hback : score Q T L ≤ k := hm mem (show k ≤ score Q T L by omega)
    omega
  have sat (a : V n) (ha : a ∈ W) : Q.q a ∈ reserve Q W := by
    by_contra hn
    apply stop _ _ _ (cert_cut Q h a) 1 (by decide)
    · simpa only [mul_one] using cut_rank Q W a
    · have hlt := Submodule.finrank_lt_finrank_of_lt (reserve_step Q ha hn)
      rw [hk]
      unfold score
      omega
  refine ⟨W,U,v,h,?_,?_⟩
  · rw [hk] at cost
    exact cost.trans (Nat.add_le_add_left (Nat.mul_le_mul_left _ (score_le Q W U)) _)
  · intro a ha b hb
    by_contra hbad
    obtain ⟨x,hx,y,hy,qx,qy,hxy⟩ := zero_pair Q ha hb (sat a ha) (sat b hb)
    apply stop _ _ _ (extend Q h hx hy qx qy) 2 (by decide)
    · have h1 := cut_rank Q W x
      have h2 := cut_rank Q (cut Q W x) y
      omega
    · have hlt : U < U ⊔ Submodule.span F {Q.b x y} := by
        refine lt_of_le_not_ge le_sup_left (fun le => hbad ?_)
        rw [← hxy]
        exact le (Submodule.mem_sup_right (Submodule.subset_span (Set.mem_singleton _)))
      have hu := Submodule.finrank_lt_finrank_of_lt hlt
      have hr := Submodule.finrank_mono (reserve_two Q hx hy)
      rw [hk]
      unfold score
      omega

/-- A coset in the sum of two copies of the zero fibre of an arbitrary
system of m quadratic Boolean functions with zero constant terms. -/
theorem quadratic_bound :
    ∃ (v : V n) (T : Submodule F (V n)),
      n ≤ finrank F T + (3*m+1)*m ∧
      ∀ w ∈ T, v + w ∈ {x | Q.q x = 0} + {x | Q.q x = 0} := by
  obtain ⟨W,U,v,h,hW,hb⟩ := maximal_cert Q
  obtain ⟨T,ht,hT,hq⟩ := last_rank Q W U hb
  refine ⟨v,T,?_,finish Q h ht hq⟩
  rw [show (3*m+1)*m = m*(3*m)+m by ring]
  omega

/-- Green 53, parity-check formulation for any colouring whose value
at 0 is constant throughout the zero fibre. -/
theorem quadratic_rows {K : ℕ} (χ : V n → Fin K)
    (hχ : ∀ x, Q.q x = 0 → χ x = χ 0) :
    ∃ (i : Fin K) (v : V n) (r : Fin ((3*m+1)*m) → V n),
      ∀ w : V n, (∀ j, ∑ t : Fin n, r j t * w t = 0) →
        v+w ∈ {x | χ x = i} + {x | χ x = i} := by
  obtain ⟨v,T,ht,h⟩ := quadratic_bound Q
  obtain ⟨r,hr⟩ := parity_rows T ht
  refine ⟨χ 0,v,r,fun w hw => ?_⟩
  have hs : {x | Q.q x = 0} ⊆ {x | χ x = χ 0} := fun x hx => hχ x hx
  exact Set.add_subset_add hs hs (h w (hr w hw))

end Quad53

namespace Quad53

variable {n : ℕ}

def diff (f : V n → F) (a x : V n) : F := f (x+a) - f x

def Degree : ℕ → (V n → F) → Prop
  | 0, f => ∀ x y, f x = f y
  | d+1, f => ∀ a, Degree d (diff f a)

end Quad53

namespace Quad53
open Finset

/-- A nonzero difference requires a nonzero endpoint, so its support
is contained in two translates of the original support. -/
lemma diff_weight {n : ℕ} (f : V n → F) (a : V n) :
    (univ.filter fun x => diff f a x ≠ 0).card ≤
      2 * (univ.filter fun x => f x ≠ 0).card := by
  let S := univ.filter fun x => f x ≠ 0
  have hsub : (univ.filter fun x => diff f a x ≠ 0) ⊆ S ∪ S.image (fun y => y-a) := by
    intro x hx
    by_cases h : f x = 0
    · have h' : f (x+a) ≠ 0 := by
        simpa [diff, h] using (mem_filter.mp hx).2
      exact mem_union.mpr (Or.inr (mem_image.mpr
        ⟨x+a, mem_filter.mpr ⟨mem_univ _, h'⟩, add_sub_cancel_right x a⟩))
    · exact mem_union.mpr (Or.inl (mem_filter.mpr ⟨mem_univ _, h⟩))
  rw [two_mul]
  exact ((card_le_card hsub).trans (card_union_le _ _)).trans
    (Nat.add_le_add le_rfl card_image_le)

/-- The support of a nonzero function of degree at most d has density
at least 2^(-d), independently of the dimension. -/
theorem min_weight {n d : ℕ} (f : V n → F) (h : Degree d f) (hne : ∃ x, f x ≠ 0) :
    Fintype.card (V n) ≤ 2^d * (Finset.univ.filter fun x => f x ≠ 0).card := by
  induction d generalizing f with
  | zero =>
    obtain ⟨y,hy⟩ := hne
    have hc : ∀ x y, f x = f y := h
    have hall : ∀ x, f x ≠ 0 := by
      intro x
      rw [hc x y]
      exact hy
    simp [hall]
  | succ d ih =>
    by_cases hall : ∀ x, f x ≠ 0
    · have hs : (univ.filter fun x => f x ≠ 0) = univ := by simp [hall]
      rw [hs,card_univ]
      exact Nat.le_mul_of_pos_left _ (by positivity)
    push Not at hall
    obtain ⟨x,hx⟩ := hall
    obtain ⟨y,hy⟩ := hne
    have hdiff : diff f (y-x) x ≠ 0 := by
      rw [diff, add_comm x, sub_add_cancel, hx, sub_zero]
      exact hy
    have hd : ∀ a, Degree d (diff f a) := h
    apply le_trans (ih _ (hd (y-x)) ⟨x,hdiff⟩)
    rw [pow_succ, mul_assoc]
    exact Nat.mul_le_mul_left _ (diff_weight f (y-x))

end Quad53

namespace Quad53

lemma deg_add {n d : ℕ} {f g : V n → F} (hf : Degree d f) (hg : Degree d g) :
    Degree d (fun x => f x + g x) := by
  induction d generalizing f g with
  | zero =>
    rw [Degree] at hf hg ⊢
    intro x y
    rw [hf x y, hg x y]
  | succ d ih =>
    rw [Degree] at hf hg ⊢
    intro t
    have e : diff (fun x => f x + g x) t = fun x => diff f t x + diff g t x := by
      funext x
      unfold diff
      ring
    rw [e]
    exact ih (hf t) (hg t)

lemma deg_shift {n d : ℕ} {f : V n → F} (hf : Degree d f) (a : V n) :
    Degree d (fun x => f (x + a)) := by
  induction d generalizing f with
  | zero =>
    rw [Degree] at hf ⊢
    intro x y
    exact hf _ _
  | succ d ih =>
    rw [Degree] at hf ⊢
    intro t
    have e : diff (fun x => f (x + a)) t = fun x => diff f t (x + a) := by
      funext x
      simp only [diff]
      rw [add_right_comm x t a]
    rw [e]
    exact ih (hf t)

lemma deg_const_mul {n d : ℕ} {f g : V n → F} (hf : Degree 0 f) (hg : Degree d g) :
    Degree d (fun x => f x * g x) := by
  rw [Degree] at hf
  induction d generalizing g with
  | zero =>
    rw [Degree] at hg ⊢
    intro x y
    rw [hf x y, hg x y]
  | succ d ih =>
    rw [Degree] at hg ⊢
    intro t
    have e : diff (fun x => f x * g x) t = fun x => f x * diff g t x := by
      funext x
      simp only [diff]
      rw [hf (x + t) x, mul_sub]
    rw [e]
    exact ih (hg t)

/-- The finite difference product rule lowers the degree of one
factor in each term. Translation preserves the other degree. -/
lemma deg_mul {n a b : ℕ} {f g : V n → F} (hf : Degree a f) (hg : Degree b g) :
    Degree (a+b) (fun x => f x * g x) := by
  induction a generalizing b f g with
  | zero =>
    rw [Nat.zero_add]
    exact deg_const_mul hf hg
  | succ a iha =>
    induction b generalizing f g with
    | zero =>
      rw [Nat.add_zero]
      simpa only [mul_comm] using deg_const_mul hg hf
    | succ b ihb =>
      rw [Nat.add_succ, Degree]
      intro t
      have e : diff (fun x => f x * g x) t =
          fun x => diff f t x * g (x + t) + f x * diff g t x := by
        funext x
        unfold diff
        ring
      rw [e]
      apply deg_add
      · rw [Nat.succ_add, ← Nat.add_succ]
        rw [Degree] at hf
        exact iha (hf t) (deg_shift hg t)
      · rw [Degree] at hg
        exact ihb hf (hg t)

lemma deg_prod {n m d : ℕ} (f : Fin m → V n → F) (hf : ∀ i, Degree d (f i)) :
    Degree (m*d) (fun x => ∏ i : Fin m, f i x) := by
  induction m with
  | zero =>
    rw [Nat.zero_mul, Degree]
    intro x y
    simp
  | succ m ih =>
    rw [Nat.succ_mul, Nat.add_comm]
    have htail := ih (fun i : Fin m => f i.succ) (fun i => hf i.succ)
    simpa only [Fin.prod_univ_succ] using deg_mul (hf 0) htail

end Quad53

namespace Quad53
open scoped Pointwise

/-- Deleting a small number of points of a quadratic zero fibre preserves
each difference that had more than twice that many witnesses. -/
theorem clean {n m : ℕ} (Q : Quad n m) (A : Set (V n)) [DecidablePred (· ∈ A)] (d : V n)
    (hp : Fintype.card (V n) ≤ 2^(3*m) *
      (Finset.univ.filter fun x => Q.q x = 0 ∧ Q.q (x+d) = 0).card)
    (he : 2^(3*m+1) * (Finset.univ.filter fun x => Q.q x = 0 ∧ x ∉ A).card <
      Fintype.card (V n)) : d ∈ A + A := by
  let W := Finset.univ.filter fun x => Q.q x = 0 ∧ Q.q (x+d) = 0
  let E := Finset.univ.filter fun x => Q.q x = 0 ∧ x ∉ A
  by_contra h
  have sub : W ⊆ E ∪ E.image (fun x => x+d) := by
    intro x hx
    obtain ⟨_,h0,h1⟩ := Finset.mem_filter.mp hx
    by_cases ha : x ∈ A
    · have hnot : x+d ∉ A := by
        intro hb
        exact h (Set.mem_add.mpr ⟨x,ha,x+d,hb,by rw [← add_assoc, twice, zero_add]⟩)
      apply Finset.mem_union.mpr
      right
      exact Finset.mem_image.mpr ⟨x+d, Finset.mem_filter.mpr ⟨Finset.mem_univ _,h1,hnot⟩,
        by rw [add_assoc, twice, add_zero]⟩
    · exact Finset.mem_union.mpr (.inl (Finset.mem_filter.mpr ⟨Finset.mem_univ _,h0,ha⟩))
  have hd : W.card ≤ 2 * E.card := by
    rw [two_mul]
    exact (Finset.card_le_card sub).trans
      ((Finset.card_union_le _ _).trans (Nat.add_le_add (Nat.le_refl _) Finset.card_image_le))
  apply he.not_ge
  rw [pow_succ, mul_assoc]
  exact hp.trans (Nat.mul_le_mul_left _ hd)

end Quad53

namespace Quad53
open Module
open scoped Pointwise

variable {n m : ℕ} (Q : Quad n m)

lemma quadratic_bit (i : Fin m) : Degree 2 (fun x => 1 + Q.q x i) := by
  rw [Degree]
  intro a
  rw [Degree]
  intro b
  rw [Degree]
  intro x y
  simp only [diff,Q.add, Pi.add_apply,map_add, LinearMap.add_apply]
  abel

lemma affine_bit (d : V n) (i : Fin m) :
    Degree 1 (fun x => 1 + (Q.q d + Q.b d x) i) := by
  rw [Degree]
  intro a
  rw [Degree]
  intro x y
  simp only [diff, map_add, Pi.add_apply]
  abel

lemma prod_nonzero (y : V m) : (∏ i, (1 + y i)) ≠ 0 ↔ y = 0 := by
  constructor
  · intro hn
    ext i
    change y i = 0
    rcases (show ∀ z : F, z = 0 ∨ z = 1 by decide) (y i) with h | h
    · exact h
    · apply (hn _).elim
      exact Finset.prod_eq_zero (Finset.mem_univ i)
        (by rw [h]; exact (by decide : (1:F)+1=0))
  · rintro rfl
    simp

lemma pair_popular (d : V n) (hd : d ∈ {x | Q.q x = 0} + {x | Q.q x = 0}) :
    Fintype.card (V n) ≤ 2^(3*m) *
      (Finset.univ.filter fun x => Q.q x = 0 ∧ Q.q (x+d) = 0).card := by
  let f : V n → F := fun x => (∏ i, (1 + Q.q x i)) * ∏ i, (1 + (Q.q d + Q.b d x) i)
  have he (x : V n) : f x ≠ 0 ↔ Q.q x = 0 ∧ Q.q (x+d) = 0 := by
    unfold f
    rw [mul_ne_zero_iff,prod_nonzero,prod_nonzero]
    apply and_congr_right
    intro hx
    rw [Q.add, hx, zero_add, Q.sym d x]
  have hg : Degree (3*m) f := by
    rw [show 3*m = m*2 + m*1 by omega]
    exact deg_mul (deg_prod (fun i x => 1 + Q.q x i) (quadratic_bit Q))
      (deg_prod (fun i x => 1 + (Q.q d + Q.b d x) i) (affine_bit Q d))
  have hn : ∃ x, f x ≠ 0 := by
    obtain ⟨x,hx,y,hy,rfl⟩ := Set.mem_add.mp hd
    exact ⟨x,(he x).mpr ⟨hx,by rw [← add_assoc,twice,zero_add]; exact hy⟩⟩
  have h := min_weight f hg hn
  simpa only [he] using h

/-- Every translate in the chosen coset has many representations. -/
theorem popular_rows :
    ∃ (v : V n) (r : Fin ((3*m+1)*m) → V n),
      ∀ w : V n, (∀ j, ∑ t : Fin n, r j t * w t = 0) →
      Fintype.card (V n) ≤ 2^(3*m) *
        (Finset.univ.filter fun x => Q.q x = 0 ∧ Q.q (x+(v+w)) = 0).card := by
  obtain ⟨v,T,ht,h⟩ := quadratic_bound Q
  obtain ⟨r,hr⟩ := parity_rows T ht
  exact ⟨v,r,fun w hw => pair_popular Q _ (h w (hr w hw))⟩

/-- Even after fewer than 2^(-3m-1) of all points are lost from the zero fibre,
the resulting sumset still contains a coset of codimension at most 3m²+m. -/
theorem robust_rows (A : Set (V n)) [DecidablePred (· ∈ A)]
    (he : 2^(3*m+1) * (Finset.univ.filter fun x => Q.q x = 0 ∧ x ∉ A).card <
      Fintype.card (V n)) :
    ∃ (v : V n) (r : Fin ((3*m+1)*m) → V n),
      ∀ w : V n, (∀ j, ∑ t : Fin n, r j t * w t = 0) → v+w ∈ A + A := by
  obtain ⟨v,r,h⟩ := popular_rows Q
  exact ⟨v,r,fun w hw => clean Q A _ (h w hw) he⟩

end Quad53

theorem OMA.solution : OMA.R_Green53_green_53_R1_H2_R2.H1 := by
  intro n m Q B h
  exact Quad53.popular_rows (Quad53.Quad.mk Q B h)

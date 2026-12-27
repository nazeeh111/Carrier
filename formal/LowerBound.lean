import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Sum

/-!
An interactive binary transcript of length b. Shorter protocols may pad their
leaves. At any realized prefix, either the first input or the second determines
the next bit over all continuations of that prefix. Both parties decode.
-/
namespace Carrier
variable {X : Type} {b d n : ℕ}

abbrev Bits (b : ℕ) := Fin b → Bool

def PrivateBits (t : X → X → Bits b) : Prop :=
  ∀ (i : Fin b) (x y : X),
    (∀ u v, (∀ j, j < i → t x y j = t u v j) → x = u → t x y i = t u v i) ∨
    (∀ u v, (∀ j, j < i → t x y j = t u v j) → y = v → t x y i = t u v i)

theorem rectangle {t : X → X → Bits b} (h : PrivateBits t)
    {x y u v : X} (e : t x y = t u v) : t x v = t x y := by
  suffices hh : ∀ k : ℕ, ∀ i : Fin b, i.val < k → t x v i = t x y i by
    funext i
    exact hh b i i.isLt
  intro k
  induction k with
  | zero => intro i hi; omega
  | succ k ih =>
    intro i hi
    have pre : ∀ j : Fin b, j < i → t x v j = t x y j := by
      intro j hj
      exact ih j (by omega)
    rcases h i x v with a | c
    · exact a x y pre rfl
    · have pre' : ∀ j : Fin b, j < i → t x v j = t u v j :=
        fun j hj => (pre j hj).trans (congrFun e j)
      exact (c u v pre' rfl).trans (congrFun e.symm i)

-- Alphabet size n + 1. For each pivot take the diagonal pair and the two
-- orientations of its adjacent off-diagonal pair, when available.
abbrev Symbol (n : ℕ) := Fin (n+1) ⊕ Fin n ⊕ Fin n
abbrev Word (n d : ℕ) := Fin d → Fin (n+1)
def first : Symbol n → Fin (n+1)
  | .inl i => i
  | .inr (.inl i) => i.castSucc
  | .inr (.inr i) => i.succ
def second : Symbol n → Fin (n+1)
  | .inl i => i
  | .inr (.inl i) => i.succ
  | .inr (.inr i) => i.castSucc

-- Trichotomy represented by two strict comparisons. Both false means equality.
def color (x y : Fin (n+1)) : Prop × Prop := (x.val < y.val, y.val < x.val)
def answer (x y : Word n d) := fun i => color (x i) (y i)

lemma sameColor {x y u v : Fin (n+1)} (h : color x y = color u v) :
    (x.val < y.val ↔ u.val < v.val) ∧ (y.val < x.val ↔ v.val < u.val) :=
  ⟨Iff.of_eq (congrArg Prod.fst h), Iff.of_eq (congrArg Prod.snd h)⟩

lemma isolated (s t : Symbol n)
    (a : color (first s) (second s) = color (first t) (second t))
    (c : color (first s) (second s) = color (first s) (second t))
    (e : color (first s) (second s) = color (first t) (second s)) : s = t := by
  have h := sameColor a
  have j := sameColor c
  have k := sameColor e
  rcases s with i | i | i <;> rcases t with l | l | l <;>
    simp [first, second] at h j k ⊢ <;> omega

theorem interactive
    (t : Word n d → Word n d → Bits b)
    (left right : Word n d → Bits b → Fin d → Prop × Prop)
    (privateBit : PrivateBits t)
    (cl : ∀ x y, left x (t x y) = answer x y)
    (cr : ∀ x y, right y (t x y) = answer x y) :
    (3*n+1)^d ≤ 2^b := by
  let encode : (Fin d → Symbol n) → Bits b := fun s =>
    t (first ∘ s) (second ∘ s)
  have separates : Function.Injective encode := by
    intro s r eq
    let x := first ∘ s
    let y := second ∘ s
    let u := first ∘ r
    let v := second ∘ r
    have e : t x y = t u v := eq
    have p : t x v = t x y := rectangle privateBit e
    have q : t u y = t x y := (rectangle privateBit e.symm).trans e.symm
    have a : answer x y = answer x v := by rw [← cl, ← cl x v, p]
    have c : answer x y = answer u y := by rw [← cr, ← cr u y, q]
    have z : answer x y = answer u v := by
      apply c.trans
      rw [← cl, ← cl u v, q, e]
    funext i
    exact isolated (s i) (r i) (congrFun z i) (congrFun a i) (congrFun c i)
  have hc := Fintype.card_le_of_injective encode separates
  change Fintype.card (Fin d → Symbol n) ≤ Fintype.card (Fin b → Bool) at hc
  rw [Fintype.card_pi_const, Fintype.card_pi_const, Fintype.card_bool] at hc
  have count : Fintype.card (Symbol n) = 3*n+1 := by
    simp only [Symbol,Fintype.card_sum,Fintype.card_fin]
    omega
  rwa [count] at hc

theorem finiteFP32
    (t : Word 4278190078 d → Word 4278190078 d → Bits b)
    (left right : Word 4278190078 d → Bits b → Fin d → Prop × Prop)
    (pb : PrivateBits t)
    (cl : ∀ x y, left x (t x y) = answer x y)
    (cr : ∀ x y, right y (t x y) = answer x y) :
    12834570235^d ≤ 2^b :=
  interactive t left right pb cl cr

#print axioms finiteFP32
end Carrier

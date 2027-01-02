------------------------------ MODULE FlexBase ------------------------------
(* CSS Flexbox 1 §9.2 Determine the flex base size and hypothetical main size
   (https://www.w3.org/TR/css-flexbox-1/#algo-main-item) on the fully-definite
   prepared domain: definite used flex basis and definite style minimum main
   size, so no child measurement is required. Exact integers; no division. *)
EXTENDS Integers, FiniteSets
CONSTANTS N, Bases, MinStyles, TransferredMaxs, PaddingSums, Margins
Items == 1..N

\* tmax = -1 represents no definite transferred maximum size.
\* The exact domain has no aspect ratio and a definite main-axis min size, so
\* the transferred minimum main size equals the style minimum.
ItemType ==
  {[basis |-> b, min_style |-> ms, tmax |-> tmax,
    pbs |-> pbs, margin |-> m] :
    b \in Bases, ms \in MinStyles, tmax \in TransferredMaxs,
    pbs \in PaddingSums, m \in Margins}
Inputs == {[items |-> items] : items \in [Items -> ItemType]}

Max(a, b) == IF a > b THEN a ELSE b
Min(a, b) == IF a < b THEN a ELSE b

PaddingFloor(t) == Max(t.basis, t.pbs)
InnerBasis(t) == PaddingFloor(t) - t.pbs
HypoMin(t) == Max(t.min_style, t.pbs)
HypoInner(t) ==
  IF t.tmax < 0
  THEN Max(PaddingFloor(t), HypoMin(t))
  ELSE Max(Min(PaddingFloor(t), t.tmax), HypoMin(t))

ItemOutput(t) ==
  [flex_basis |-> PaddingFloor(t),
   inner_flex_basis |-> InnerBasis(t),
   resolved_minimum_main_size |-> t.min_style,
   hypothetical_inner_main |-> HypoInner(t),
   hypothetical_outer_main |-> HypoInner(t) + t.margin]

Reference(in) == [i \in Items |-> ItemOutput(in.items[i])]
=============================================================================

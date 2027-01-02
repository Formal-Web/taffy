------------------------------ MODULE Flex ------------------------------
(* CSS Flexbox 9.7, one line, growing case, flex factors >= 1, no margins
   or gaps. Mirrors resolve_flexible_lengths in src/compute/flexbox.rs *)
EXTENDS Integers, FiniteSets
CONSTANTS N, Factors, Bases, Bounds, Widths
Items == 1..N

\* All lengths are multiples of 2520 = lcm(1..9), so every division is exact.
U == 2520
ItemType == {[f |-> f, b |-> b * U, lo |-> m[1] * U, hi |-> m[2] * U] :
               f \in Factors, b \in Bases, m \in Bounds}

RECURSIVE Sum(_, _)
Sum(F, S) == IF S = {} THEN 0
             ELSE LET i == CHOOSE i \in S : TRUE IN F[i] + Sum(F, S \ {i})

Max(a, b) == IF a > b THEN a ELSE b
Min(a, b) == IF a < b THEN a ELSE b
Clamp(v, it) == Max(it.lo, Min(it.hi, v))

Inputs == {in \in [item : [Items -> ItemType], w : {w * U : w \in Widths}] :
             Sum([i \in Items |-> Clamp(in.item[i].b, in.item[i])], Items) < in.w}

\* Items that are frozen before the loop starts
Frozen0(in) == [i \in Items |-> in.item[i].b > Clamp(in.item[i].b, in.item[i])]
Target0(in) == [i \in Items |-> Clamp(in.item[i].b, in.item[i])]

\* What one item proposes, given which items are frozen and at what size
Proposal(in, frozen, target, i) ==
  LET used == Sum([j \in Items |-> IF frozen[j] THEN target[j]
                                   ELSE in.item[j].b], Items)
      factors == Sum([j \in Items |-> IF frozen[j] THEN 0
                                      ELSE in.item[j].f], Items)
  IN in.item[i].b + ((in.w - used) \div factors) * in.item[i].f

Freezes(total, v) == IF total > 0 THEN v > 0
                     ELSE IF total < 0 THEN v < 0 ELSE TRUE

\* The reference: the whole loop, one round after another
RECURSIVE Loop(_, _, _)
Loop(in, frozen, target) ==
  IF \A i \in Items : frozen[i] THEN target
  ELSE LET p == [i \in Items |-> IF frozen[i] THEN target[i]
                                 ELSE Proposal(in, frozen, target, i)]
           c == [i \in Items |-> IF frozen[i] THEN target[i]
                                 ELSE Clamp(p[i], in.item[i])]
           total == Sum([i \in Items |-> c[i] - p[i]], Items)
       IN Loop(in, [i \in Items |-> frozen[i] \/ Freezes(total, c[i] - p[i])], c)

Reference(in) == Loop(in, Frozen0(in), Target0(in))
=============================================================================

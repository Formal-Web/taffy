--------------------------- MODULE FlexOnePass --------------------------
(* Candidate without the freeze loop: every final size is
   clamp(basis + lambda * factor) for one shared lambda. *)
EXTENDS Flex
VARIABLE in

Size(x, i, l) == Clamp(x.item[i].b + l * x.item[i].f, x.item[i])
Total(x, l) == Sum([i \in Items |-> Size(x, i, l)], Items)

\* lambdas at which some item starts or stops growing
Points(x) == {0} \cup {l \in
    {(x.item[i].lo - x.item[i].b) \div x.item[i].f : i \in Items} \cup
    {(x.item[i].hi - x.item[i].b) \div x.item[i].f : i \in Items} : l >= 0}

OnePass(x) ==
  LET ok == {p \in Points(x) : Total(x, p) <= x.w}
      L == CHOOSE p \in ok : \A q \in ok : q <= p
      growing == {i \in Items :
                    /\ x.item[i].b + L * x.item[i].f >= x.item[i].lo
                    /\ x.item[i].b + L * x.item[i].f <  x.item[i].hi}
      f == Sum([i \in Items |-> x.item[i].f], growing)
      lambda == IF growing = {} THEN L ELSE L + (x.w - Total(x, L)) \div f
  IN [i \in Items |-> Size(x, i, lambda)]

Init == in \in Inputs
Next == UNCHANGED in
Equivalent == OnePass(in) = Reference(in)
=============================================================================

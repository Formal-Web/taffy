---- MODULE MC_FlexAlign ----
EXTENDS FlexAlign
IT == {
  [outerMain |-> 12, outerCross |-> 12, baseline |-> 0,
   autoLeft |-> FALSE, autoRight |-> FALSE, autoTop |-> FALSE, autoBottom |-> FALSE,
   align |-> 6, safe |-> FALSE],
  [outerMain |-> 24, outerCross |-> 12, baseline |-> 0,
   autoLeft |-> TRUE, autoRight |-> FALSE, autoTop |-> FALSE, autoBottom |-> FALSE,
   align |-> 0, safe |-> FALSE],
  [outerMain |-> 12, outerCross |-> 24, baseline |-> 12,
   autoLeft |-> FALSE, autoRight |-> FALSE, autoTop |-> FALSE, autoBottom |-> TRUE,
   align |-> 5, safe |-> TRUE]
}
JUST == {1, 6, 7}
ALIGNC == {0, 4, 6}
RW == {TRUE, FALSE}
IWS == {TRUE}
GAPS == {12}
IM == {12, 24}
IC == {12}
LCS == {12}
TCS == {12}
VARIABLE in
Init == in \in Inputs
Next == UNCHANGED in
Invariant == in \in Inputs
====

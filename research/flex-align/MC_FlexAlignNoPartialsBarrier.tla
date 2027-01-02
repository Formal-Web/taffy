---- MODULE MC_FlexAlignNoPartialsBarrier ----
EXTENDS FlexAlignWorkgroup
IT == {
  [outerMain |-> 12, outerCross |-> 12, baseline |-> 0,
   autoLeft |-> FALSE, autoRight |-> FALSE, autoTop |-> FALSE, autoBottom |-> FALSE,
   align |-> 0, safe |-> FALSE],
  [outerMain |-> 24, outerCross |-> 12, baseline |-> 12,
   autoLeft |-> TRUE, autoRight |-> FALSE, autoTop |-> FALSE, autoBottom |-> FALSE,
   align |-> 5, safe |-> FALSE]
}
JUST == {1, 6}
ALIGNC == {4, 6}
RW == {TRUE, FALSE}
DF == {FALSE}
TR == {TRUE}
GAPS == {12}
IM == {12}
IC == {12}
LCS == {12}
TCS == {12}
====

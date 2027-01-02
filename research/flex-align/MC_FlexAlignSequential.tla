---- MODULE MC_FlexAlignSequential ----
EXTENDS FlexAlignSequential
IT == {
  [outerMain |-> 12, outerCross |-> 12, baseline |-> 0,
   autoLeft |-> FALSE, autoRight |-> FALSE, autoTop |-> FALSE, autoBottom |-> FALSE,
   align |-> 0, safe |-> FALSE],
  [outerMain |-> 24, outerCross |-> 24, baseline |-> 12,
   autoLeft |-> TRUE, autoRight |-> FALSE, autoTop |-> FALSE, autoBottom |-> FALSE,
   align |-> 5, safe |-> FALSE],
  [outerMain |-> 12, outerCross |-> 24, baseline |-> 12,
   autoLeft |-> FALSE, autoRight |-> FALSE, autoTop |-> FALSE, autoBottom |-> TRUE,
   align |-> 4, safe |-> TRUE]
}
JUST == {1, 6}
ALIGNC == {4, 6}
RW == {TRUE, FALSE}
DF == {FALSE}
TR == {TRUE}
GAPS == {12}
IM == {12, 24}
IC == {12, 24}
LCS == {12}
TCS == {12}
====
